import json
import pickle

import numpy as np
import pytest

from index import build_index
from retrieve import RetrievalError, Retriever


CHUNKS = [
    {
        "chunk_id": "code-91",
        "source": "faa.pdf",
        "page": 1,
        "heading": "Rules",
        "text": "FAR 91.3 requires the pilot in command to be responsible for operation of the aircraft.",
    },
    {
        "chunk_id": "weather",
        "source": "faa.pdf",
        "page": 2,
        "heading": "Weather",
        "text": "Minimum visibility and cloud clearance requirements apply when flying in instrument weather.",
    },
    {
        "chunk_id": "altimeter",
        "source": "faa.pdf",
        "page": 3,
        "heading": "Altimeter",
        "text": "Set the altimeter to the current local pressure before departure.",
    },
]


class FakeEmbeddingEncoder:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, **kwargs):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([
                1.0 if "weather" in lowered or "instrument" in lowered else 0.0,
                1.0 if "visibility" in lowered or "cloud" in lowered else 0.0,
                1.0 if "pilot" in lowered or "responsible" in lowered else 0.0,
            ])
        return np.asarray(vectors, dtype=np.float32)


class FakeReranker:
    def predict(self, pairs):
        return np.asarray([1.0 if "instrument" in text.lower() or "visibility" in text.lower() else 0.0
                           for _question, text in pairs])


@pytest.fixture
def search_index(tmp_path):
    chunks_file = tmp_path / "chunks.jsonl"
    with chunks_file.open("w", encoding="utf-8") as handle:
        for chunk in CHUNKS:
            handle.write(json.dumps(chunk) + "\n")

    index_dir = tmp_path / "index"
    result = build_index(
        chunks_file,
        index_dir,
        model=FakeEmbeddingEncoder(),
    )
    return index_dir, result


def test_exact_code_found_by_bm25(search_index):
    index_dir, _ = search_index
    retriever = Retriever(index_dir=index_dir, embedding_encoder=FakeEmbeddingEncoder())
    results = retriever.retrieve("FAR 91.3", mode="bm25", reranker=False)
    assert results["top20"][0]["chunk_id"] == "code-91"


def test_reworded_question_found_by_meaning(search_index):
    index_dir, _ = search_index
    retriever = Retriever(index_dir=index_dir, embedding_encoder=FakeEmbeddingEncoder())
    results = retriever.retrieve(
        "What restrictions apply to low visibility cloud flying?",
        mode="vector",
        reranker=False,
    )
    assert results["top20"][0]["chunk_id"] == "weather"


def test_hybrid_results_have_no_duplicates(search_index):
    index_dir, _ = search_index
    retriever = Retriever(index_dir=index_dir, embedding_encoder=FakeEmbeddingEncoder())
    results = retriever.retrieve("visibility weather", mode="hybrid", reranker=False)
    ids = [result["chunk_id"] for result in results["top20"]]
    assert len(ids) == len(set(ids))
    assert len(results["top20"]) <= 20


def test_reranker_off_and_on(search_index):
    index_dir, _ = search_index
    retriever = Retriever(
        index_dir=index_dir,
        embedding_encoder=FakeEmbeddingEncoder(),
        reranker=FakeReranker(),
    )
    off = retriever.retrieve("instrument weather", mode="hybrid", reranker=False)
    on = retriever.retrieve("instrument weather", mode="hybrid", reranker=True)
    assert len(off["top5"]) <= 5
    assert len(on["top5"]) <= 5
    assert on["top5"][0]["reranker_score"] is not None
    assert all(result["reranker_score"] is None for result in off["top5"])


def test_empty_question_and_missing_index(tmp_path):
    with pytest.raises(RetrievalError, match="Search index is missing"):
        Retriever(
            index_dir=tmp_path / "missing",
            embedding_encoder=FakeEmbeddingEncoder(),
        )


def test_empty_question(search_index):
    index_dir, _ = search_index
    retriever = Retriever(
        index_dir=index_dir,
        embedding_encoder=FakeEmbeddingEncoder(),
    )
    with pytest.raises(RetrievalError, match="Question cannot be empty"):
        retriever.retrieve("   ", mode="hybrid", reranker=False)
