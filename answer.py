import argparse
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from config import (
    ANSWER_PROMPT_FILE,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    SEARCH_INDEX_DIR,
    TRACES_DIR,
)
from llm import LLMError, call_openai_compatible
from retrieve import RetrievalError, retrieve


NOT_FOUND = "Not found in the documents"
CitationValidator = Callable[[str, list[dict[str, Any]]], str]


class AnswerError(RuntimeError):
    pass


def load_answer_prompt(path: Path = ANSWER_PROMPT_FILE) -> str:
    path = Path(path)
    if not path.exists():
        raise AnswerError(f"Answer prompt file does not exist: {path}")
    return path.read_text(encoding="utf-8")


def build_prompt(question: str, top5: list[dict[str, Any]], prompt_template: str) -> str:
    evidence_lines = []
    for index, chunk in enumerate(top5, start=1):
        evidence_lines.append(
            f"[Evidence {index}] chunk_id={chunk['chunk_id']} "
            f"source={chunk['source']} page={chunk['page']}\n{chunk['text']}"
        )
    return prompt_template.format(
        question=question,
        evidence="\n\n".join(evidence_lines),
    )


def validate_citations(answer: str, chunks: list[dict[str, Any]]) -> str:
    allowed = {(str(chunk["source"]), int(chunk["page"])) for chunk in chunks}
    citations = re.findall(r"\[([^,\]\n]+), page ([0-9]+)\]", answer)
    for source, page in citations:
        if (source.strip(), int(page)) not in allowed:
            return NOT_FOUND
    return answer


def save_trace(
    trace_id: str,
    question: str,
    top20: list[dict[str, Any]],
    top5: list[dict[str, Any]],
    prompt: str,
    answer: str,
    model: str,
    time_taken: float,
    traces_dir: Path = TRACES_DIR,
) -> Path:
    traces_dir = Path(traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_path = traces_dir / f"{trace_id}.json"
    trace = {
        "id": trace_id,
        "question": question,
        "top20": top20,
        "top5": top5,
        "final_prompt": prompt,
        "answer": answer,
        "model": model,
        "time_taken": time_taken,
    }
    trace_path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return trace_path


def answer_question(
    question: str,
    mode: str = "hybrid",
    reranker: bool = True,
    index_dir: Path = SEARCH_INDEX_DIR,
    prompt_path: Path = ANSWER_PROMPT_FILE,
    traces_dir: Path = TRACES_DIR,
    model_caller: Callable[[str], str] = call_openai_compatible,
    model_name: str | None = None,
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        raise AnswerError("Question cannot be empty")

    started = time.perf_counter()
    try:
        retrieval = retrieve(
            question,
            mode=mode,
            reranker=reranker,
            index_dir=index_dir,
        )
    except RetrievalError as exc:
        raise AnswerError(str(exc)) from exc

    top20 = retrieval["top20"]
    top5 = retrieval["top5"]
    if not top20 or not top5:
        final_answer = NOT_FOUND
        final_prompt = ""
    else:
        final_prompt = build_prompt(
            question,
            top5,
            load_answer_prompt(prompt_path),
        )
        try:
            final_answer = model_caller(final_prompt)
        except LLMError as exc:
            raise AnswerError(str(exc)) from exc
        final_answer = validate_citations(final_answer, top20)

    elapsed = time.perf_counter() - started
    import os

    model_name = model_name or os.getenv("LLM_MODEL", "")
    trace_id = str(uuid.uuid4())
    trace_path = save_trace(
        trace_id,
        question,
        top20,
        top5,
        final_prompt,
        final_answer,
        model_name,
        elapsed,
        traces_dir,
    )
    return {
        "id": trace_id,
        "answer": final_answer,
        "top20": top20,
        "top5": top5,
        "trace_path": str(trace_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer an aviation PDF question")
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--reranker", choices=["on", "off"], default="on")
    parser.add_argument("--index-dir", type=Path, default=SEARCH_INDEX_DIR)
    args = parser.parse_args()

    question = args.question or input("Question: ")
    try:
        result = answer_question(
            question,
            mode=args.mode,
            reranker=args.reranker == "on",
            index_dir=args.index_dir,
        )
    except (AnswerError, LLMError) as exc:
        parser.error(str(exc))

    print(result["answer"])
    print(f"Trace: {result['trace_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
