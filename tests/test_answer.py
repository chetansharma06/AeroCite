import json

import pytest

import answer
from llm import LLMError


TOP20 = [
    {
        "chunk_id": "chunk-1",
        "source": "faa.pdf",
        "page": 7,
        "text": "FAR 91.3 assigns final responsibility to the pilot in command.",
        "vector_score": 0.9,
        "bm25_score": 4.0,
        "rrf_score": 0.03,
        "reranker_score": 0.8,
    },
]


def test_answer_citation_and_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(
        answer,
        "retrieve",
        lambda *args, **kwargs: {"top20": TOP20, "top5": TOP20},
    )
    trace_dir = tmp_path / "traces"

    result = answer.answer_question(
        "Who is responsible?",
        traces_dir=trace_dir,
        model_caller=lambda prompt: "The pilot in command is responsible [faa.pdf, page 7]",
        model_name="test-model",
    )

    assert "[faa.pdf, page 7]" in result["answer"]
    trace_path = trace_dir / f"{result['id']}.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert set(trace) >= {
        "id",
        "question",
        "top20",
        "top5",
        "final_prompt",
        "answer",
        "model",
        "time_taken",
    }
    assert "api_key" not in trace_path.read_text(encoding="utf-8").lower()


def test_invalid_citation_becomes_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(
        answer,
        "retrieve",
        lambda *args, **kwargs: {"top20": TOP20, "top5": TOP20},
    )

    result = answer.answer_question(
        "What does the unknown document say?",
        traces_dir=tmp_path,
        model_caller=lambda prompt: "It says unknown [other.pdf, page 99]",
        model_name="test-model",
    )
    assert result["answer"] == answer.NOT_FOUND


def test_no_evidence_returns_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(
        answer,
        "retrieve",
        lambda *args, **kwargs: {"top20": [], "top5": []},
    )

    result = answer.answer_question(
        "What does it say?",
        traces_dir=tmp_path,
        model_caller=lambda prompt: pytest.fail("Model should not be called"),
        model_name="test-model",
    )
    assert result["answer"] == answer.NOT_FOUND


def test_model_timeout_error(monkeypatch, tmp_path):
    monkeypatch.setattr(
        answer,
        "retrieve",
        lambda *args, **kwargs: {"top20": TOP20, "top5": TOP20},
    )

    def timeout(_prompt):
        raise LLMError("LLM API request timed out")

    with pytest.raises(answer.AnswerError, match="timed out"):
        answer.answer_question(
            "Who is responsible?",
            traces_dir=tmp_path,
            model_caller=timeout,
            model_name="test-model",
        )


def test_empty_question(monkeypatch, tmp_path):
    monkeypatch.setattr(
        answer,
        "retrieve",
        lambda *args, **kwargs: {"top20": TOP20, "top5": TOP20},
    )
    with pytest.raises(answer.AnswerError, match="Question cannot be empty"):
        answer.answer_question("   ", traces_dir=tmp_path)
