import json

import fitz
import pytest

from ingest import PDFIngestionError, ingest_pdfs


def make_pdf(path: fitz.Document, text_lines: list[str]) -> None:
    page = path.new_page()
    y = 72
    for line in text_lines:
        page.insert_text((72, y), line)
        y += 18


def test_ingest_pdf_pages_headings_chunks_and_stable_ids(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    output_file = tmp_path / "storage" / "chunks.jsonl"

    pdf_path = data_dir / "sample.pdf"
    document = fitz.open()
    make_pdf(
        document,
        [
            "1. Flight Rules",
            "Pilots must follow the published flight rules.",
            *[f"Additional rule detail number {number}." for number in range(1, 90)],
        ],
    )
    make_pdf(
        document,
        [
            "2. Weather",
            "Weather reports describe visibility and wind conditions.",
        ],
    )
    document.save(pdf_path)
    document.close()

    chunks, blank_pages = ingest_pdfs(data_dir, output_file)

    assert chunks
    assert blank_pages == []
    assert any(chunk["page"] == 1 for chunk in chunks)
    assert any(chunk["page"] == 2 for chunk in chunks)
    assert all(chunk["heading"] in {"1. Flight Rules", "2. Weather", "Document"} for chunk in chunks)
    assert all(chunk["text"].strip() for chunk in chunks)
    assert all(len(chunk["text"].split()) <= 400 for chunk in chunks)

    first_ids = [chunk["chunk_id"] for chunk in chunks]
    chunks_again, blank_again = ingest_pdfs(data_dir, output_file)
    second_ids = [chunk["chunk_id"] for chunk in chunks_again]

    assert second_ids == first_ids
    assert blank_again == blank_pages

    lines = output_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(chunks)
    assert json.loads(lines[0])["source"] == "sample.pdf"


def test_reports_blank_page(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pdf_path = data_dir / "blank.pdf"

    document = fitz.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    with pytest.raises(PDFIngestionError, match="no extractable text"):
        ingest_pdfs(data_dir, tmp_path / "chunks.jsonl")


def test_broken_pdf_has_clear_error(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "broken.pdf").write_bytes(b"this is not a pdf")

    with pytest.raises(PDFIngestionError, match="Cannot open PDF"):
        ingest_pdfs(data_dir, tmp_path / "chunks.jsonl")


def test_missing_pdf_directory_has_clear_error(tmp_path):
    with pytest.raises(PDFIngestionError, match="Data directory does not exist"):
        ingest_pdfs(tmp_path / "missing", tmp_path / "chunks.jsonl")
