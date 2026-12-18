import json
import uuid

import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from answer import answer_question
from index import build_index
from ingest import ingest_pdfs


class FakeEmbeddingEncoder:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, **kwargs):
        return np.ones((len(texts), 2), dtype=np.float32)


def create_client(handler=None):
    application = app_module.create_app(answer_handler=handler or app_module.answer_question)
    return TestClient(application)


def test_health_and_root():
    client = create_client()
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200
    assert "AeroCite" in page.text


def test_ask_with_mocked_model_and_get_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "TRACES_DIR", tmp_path / "traces")
    trace_id = str(uuid.uuid4())
    response_data = {
        "id": trace_id,
        "answer": "The pilot is responsible [faa.pdf, page 7]",
        "top20": [{"chunk_id": "c1", "source": "faa.pdf", "page": 7, "text": "Evidence", "vector_score": 0.9}],
        "top5": [],
        "trace_path": str(tmp_path / "traces" / f"{trace_id}.json"),
    }

    def mocked_answer(question, **kwargs):
        assert question == "Who is responsible?"
        (tmp_path / "traces").mkdir(exist_ok=True)
        (tmp_path / "traces" / f"{trace_id}.json").write_text(
            json.dumps({"id": trace_id, "question": question}),
            encoding="utf-8",
        )
        return response_data

    client = create_client(mocked_answer)
    response = client.post("/ask", json={"question": "Who is responsible?"})

    assert response.status_code == 200
    assert response.json()["answer"] == response_data["answer"]
    trace = client.get(f"/trace/{trace_id}")
    assert trace.status_code == 200
    assert trace.json()["id"] == trace_id


@pytest.mark.parametrize(
    "question",
    ["", "  ", "x" * 2001],
)
def test_invalid_questions_rejected(question):
    client = create_client()
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 422


def test_search_returns_evidence_without_answer_generation(monkeypatch, tmp_path):
    def mocked_search(question, **kwargs):
        assert question == "Find pilot authority"
        return {
            "top20": [{"chunk_id": "c1", "source": "faa.pdf", "page": 2, "text": "Evidence"}],
            "top5": [{"chunk_id": "c1", "source": "faa.pdf", "page": 2, "text": "Evidence"}],
        }

    application = app_module.create_app(
        answer_handler=lambda *args, **kwargs: pytest.fail("Answer handler should not run"),
        search_handler=mocked_search,
    )
    response = TestClient(application).post(
        "/search",
        json={"question": "Find pilot authority", "mode": "hybrid", "reranker": True},
    )

    assert response.status_code == 200
    assert response.json()["top20"][0]["page"] == 2


@pytest.mark.parametrize(
    "trace_id",
    ["../secret", "%2e%2e%2fsecret", "not-a-uuid", "11111111-1111-1111-1111-111111111111"],
)
def test_unknown_or_unsafe_trace_ids_return_404(tmp_path, monkeypatch, trace_id):
    monkeypatch.setattr(app_module, "TRACES_DIR", tmp_path)
    client = create_client()
    response = client.get(f"/trace/{trace_id}")
    assert response.status_code == 404


def test_end_to_end_pdf_to_cited_answer(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pdf_path = data_dir / "faa.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        "FAR 91.3 Responsibility. The pilot in command is directly responsible "
        "for and is the final authority as to the operation of that aircraft.",
    )
    document.save(pdf_path)
    document.close()

    chunks_file = tmp_path / "chunks.jsonl"
    chunks, no_text_pages = ingest_pdfs(data_dir, chunks_file)
    assert no_text_pages == []
    assert chunks

    index_dir = tmp_path / "index"
    build_index(chunks_file, index_dir, model=FakeEmbeddingEncoder())
    traces_dir = tmp_path / "traces"
    monkeypatch.setattr(app_module, "SEARCH_INDEX_DIR", index_dir)
    monkeypatch.setattr(app_module, "TRACES_DIR", traces_dir)

    def mocked_answer(question, mode, reranker, index_dir, traces_dir):
        return answer_question(
            question,
            mode=mode,
            reranker=reranker,
            index_dir=index_dir,
            traces_dir=traces_dir,
            model_caller=lambda prompt: "The pilot in command is responsible [faa.pdf, page 1]",
            model_name="mock-test-model",
        )

    client = create_client(mocked_answer)
    response = client.post(
        "/ask",
        json={"question": "Who has authority for aircraft operation?", "mode": "bm25", "reranker": False},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["answer"] == "The pilot in command is responsible [faa.pdf, page 1]"
    assert result["top5"][0]["source"] == "faa.pdf"
    assert result["top5"][0]["page"] == 1
    trace = client.get(f"/trace/{result['id']}")
    assert trace.status_code == 200
    assert trace.json()["answer"] == result["answer"]
