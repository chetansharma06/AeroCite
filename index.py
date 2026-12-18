import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from config import (
    BM25_FILE,
    CHUNKS_FILE,
    EMBEDDINGS_FILE,
    EMBEDDING_MODEL,
    METADATA_FILE,
    SEARCH_INDEX_DIR,
)


class IndexBuildError(RuntimeError):
    pass


def tokenize(text: str) -> list[str]:
    import re

    return re.findall(r"[A-Za-z0-9]+", text.lower())


def load_chunks(chunks_file: Path = CHUNKS_FILE) -> list[dict[str, Any]]:
    chunks_file = Path(chunks_file)
    if not chunks_file.exists():
        raise IndexBuildError(f"Chunks file does not exist: {chunks_file}")

    chunks: list[dict[str, Any]] = []
    with chunks_file.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IndexBuildError(
                    f"Invalid JSON on line {line_number} of {chunks_file}: {exc}"
                ) from exc

            missing = {"chunk_id", "source", "page", "text"} - chunk.keys()
            if missing:
                raise IndexBuildError(
                    f"Chunk on line {line_number} is missing fields: {sorted(missing)}"
                )
            chunks.append(chunk)

    if not chunks:
        raise IndexBuildError(f"No chunks found in {chunks_file}")
    return chunks


def build_index(
    chunks_file: Path = CHUNKS_FILE,
    index_dir: Path = SEARCH_INDEX_DIR,
    embedding_model: str = EMBEDDING_MODEL,
    model: Any = None,
) -> dict[str, Any]:
    chunks = load_chunks(chunks_file)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(embedding_model)

    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise IndexBuildError("Embedding model returned an unexpected result shape")

    bm25 = BM25Okapi([tokenize(text) for text in texts])

    np.save(index_dir / "embeddings.npy", embeddings)
    with (index_dir / "bm25.pkl").open("wb") as handle:
        pickle.dump(bm25, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (index_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "embedding_model": embedding_model,
                "chunks": chunks,
            },
            handle,
            ensure_ascii=False,
        )

    return {
        "count": len(chunks),
        "embedding_model": embedding_model,
        "index_dir": str(index_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the AeroCite search index")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_FILE)
    parser.add_argument("--index-dir", type=Path, default=SEARCH_INDEX_DIR)
    args = parser.parse_args()

    try:
        result = build_index(args.chunks, args.index_dir)
    except Exception as exc:
        parser.error(str(exc))

    print(
        f"Built search index with {result['count']} chunks in "
        f"{result['index_dir']} using {result['embedding_model']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
