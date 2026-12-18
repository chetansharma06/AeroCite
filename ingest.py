import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable, Iterator

import fitz

from config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNKS_FILE,
    DATA_DIR,
    MAX_CHUNK_TOKENS,
)


class PDFIngestionError(RuntimeError):
    pass


HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?)|(?:[A-Z][A-Z0-9 &/-]*))\s*[A-Z0-9][A-Z0-9 ,;:()./&'-]*$"
)


def count_tokens(text: str) -> int:
    return len(text.split())


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 120:
        return False

    numbered = re.match(r"^(\d+(?:\.\d+)*)[.\s]+(.+)$", line)
    if numbered:
        title = numbered.group(2).strip()
        return len(title.split()) <= 12

    if line.isupper() and len(line.split()) <= 15:
        return True

    words = line.split()
    if len(words) <= 10 and line.endswith(":"):
        return True

    return bool(
        re.fullmatch(
            r"[A-Z][A-Za-z0-9 ,;:()/&-]*",
            line,
        )
        and len(words) <= 8
        and sum(1 for word in words if word[:1].isupper()) == len(words)
    )


def extract_page_text(page: fitz.Page) -> tuple[str, list[str]]:
    blocks = page.get_text("dict").get("blocks", [])
    extracted_lines: list[str] = []

    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = " ".join(
                span.get("text", "").strip()
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ).strip()
            if text:
                extracted_lines.append(text)

    text = "\n".join(extracted_lines).strip()
    return text, extracted_lines


def format_table_lines(lines: Iterable[str]) -> list[str]:
    formatted: list[str] = []
    recent: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        column_gaps = len(re.findall(r"\s{3,}", stripped))
        tabular = column_gaps >= 1 or "|" in stripped
        if tabular:
            if "|" not in stripped:
                parts = [part.strip() for part in re.split(r"\s{3,}", stripped) if part.strip()]
            else:
                parts = [part.strip() for part in stripped.split("|") if part.strip()]

            if len(parts) >= 2:
                if not recent:
                    recent = parts
                    formatted.append(" | ".join(parts))
                else:
                    formatted.append(" | ".join(f"{name}: {value}" for name, value in zip(recent, parts)))
                continue

        formatted.append(stripped)
        recent = []

    return formatted


def split_headed_text(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    heading = "Document"
    section_lines: list[str] = []

    for line in lines:
        if is_heading(line):
            if section_lines:
                yield heading, "\n".join(section_lines).strip()
            heading = line.strip()
            section_lines = []
        else:
            section_lines.append(line.strip())

    if section_lines:
        yield heading, "\n".join(section_lines).strip()


def split_with_overlap(text: str, heading: str) -> Iterator[str]:
    words = text.split()
    if not words:
        return

    heading_prefix = f"{heading}\n" if heading and heading != "Document" else ""
    heading_tokens = count_tokens(heading_prefix)
    content_limit = max(1, MAX_CHUNK_TOKENS - heading_tokens)
    start = 0
    while start < len(words):
        end = min(start + content_limit, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()

        if heading_prefix:
            chunk_text = heading_prefix + chunk_text

        yield chunk_text
        if end >= len(words):
            break
        start = end - CHUNK_OVERLAP_TOKENS


def stable_chunk_id(source: str, page: int, heading: str, text: str, index: int) -> str:
    canonical = json.dumps(
        {
            "source": source,
            "page": page,
            "heading": heading,
            "text": text,
            "index": index,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ingest_pdfs(data_dir: Path = DATA_DIR, output_file: Path = CHUNKS_FILE) -> tuple[list[dict], list[str]]:
    data_dir = Path(data_dir)
    output_file = Path(output_file)

    if not data_dir.exists():
        raise PDFIngestionError(f"Data directory does not exist: {data_dir}")

    pdf_paths = sorted(path for path in data_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf")
    if not pdf_paths:
        raise PDFIngestionError(f"No PDF files found in {data_dir}")

    chunks: list[dict] = []
    blank_pages: list[str] = []
    chunk_index = 0

    for pdf_path in pdf_paths:
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise PDFIngestionError(f"Cannot open PDF '{pdf_path.name}': {exc}") from exc

        try:
            if document.page_count == 0:
                raise PDFIngestionError(f"PDF '{pdf_path.name}' is empty: it has no pages")

            pdf_had_text = False
            for page_number in range(document.page_count):
                page = document.load_page(page_number)
                page_text, lines = extract_page_text(page)
                if not page_text:
                    blank_pages.append(f"{pdf_path.name}:page {page_number + 1}")
                    continue

                pdf_had_text = True
                table_formatted = format_table_lines(lines)
                for heading, section_text in split_headed_text(table_formatted):
                    for chunk_text in split_with_overlap(section_text, heading):
                        if not chunk_text.strip():
                            continue
                        if count_tokens(chunk_text) > MAX_CHUNK_TOKENS:
                            raise PDFIngestionError(
                                f"Chunk exceeds {MAX_CHUNK_TOKENS} tokens: "
                                f"{pdf_path.name}, page {page_number + 1}"
                            )

                        chunk = {
                            "chunk_id": stable_chunk_id(
                                pdf_path.name,
                                page_number + 1,
                                heading,
                                chunk_text,
                                chunk_index,
                            ),
                            "source": pdf_path.name,
                            "page": page_number + 1,
                            "heading": heading,
                            "text": chunk_text,
                        }
                        chunks.append(chunk)
                        chunk_index += 1

            if not pdf_had_text:
                raise PDFIngestionError(
                    f"PDF '{pdf_path.name}' is empty: no extractable text found on any page"
                )
        finally:
            document.close()

    if not chunks:
        raise PDFIngestionError("No text chunks could be created")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return chunks, blank_pages


def print_random_chunks(chunks: list[dict], count: int = 10) -> None:
    print("\nRandom chunk sample:")
    if not chunks:
        print("(no chunks)")
        return

    sample = random.Random(0).sample(chunks, k=min(count, len(chunks)))
    for chunk in sample:
        preview = chunk["text"].replace("\n", " ")
        print(
            f"- {chunk['source']} page {chunk['page']} "
            f"[{chunk['heading']}]: {preview[:500]}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest FAA PDFs into JSONL chunks")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=CHUNKS_FILE)
    args = parser.parse_args()

    try:
        chunks, blank_pages = ingest_pdfs(args.data_dir, args.output)
    except PDFIngestionError as exc:
        parser.error(str(exc))

    for blank_page in blank_pages:
        print(f"WARNING: no extractable text: {blank_page}")
    print(f"Wrote {len(chunks)} chunks to {args.output}")
    print_random_chunks(chunks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
