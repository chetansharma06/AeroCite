import argparse
import csv
import json
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from answer import NOT_FOUND, answer_question
from config import SEARCH_INDEX_DIR


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_QUESTIONS_FILE = PROJECT_ROOT / "questions.jsonl"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def load_questions(path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Each JSONL record must be an object")
            except (json.JSONDecodeError, ValueError) as exc:
                questions.append(
                    {
                        "question_id": f"line-{line_number}",
                        "category": "invalid",
                        "question": "",
                        "_input_error": f"Invalid question record on line {line_number}: {exc}",
                    }
                )
                continue
            record.setdefault("question_id", f"line-{line_number}")
            questions.append(record)
    return questions


def _page_key(page: dict[str, Any]) -> tuple[str, int]:
    source = page.get("source")
    number = page.get("page")
    if not isinstance(source, str) or not source or not isinstance(number, int) or number < 1:
        raise ValueError("Expected page entries need a source and positive integer page")
    return source, number


def calculate_page_recall(
    expected_pages: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
) -> float | None:
    if not expected_pages:
        return None
    expected = {_page_key(page) for page in expected_pages}
    retrieved = {
        (str(chunk.get("source", "")), chunk.get("page"))
        for chunk in retrieved_chunks
    }
    return len(expected & retrieved) / len(expected)


def evaluate_questions(
    questions: list[dict[str, Any]],
    answer_fn: Callable[..., dict[str, Any]] = answer_question,
    mode: str = "hybrid",
    reranker: bool = True,
    index_dir: Path = SEARCH_INDEX_DIR,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    for question in questions:
        question_id = str(question.get("question_id", "unknown"))
        text = question.get("question", "")
        row: dict[str, Any] = {
            "question_id": question_id,
            "category": question.get("category", ""),
            "question": text if isinstance(text, str) else "",
            "answerable": question.get("answerable"),
            "expected_answer": question.get("expected_answer", ""),
            "actual_answer": "",
            "expected_pages": question.get("expected_pages", []),
            "retrieved_pages": [],
            "recall_at_20": None,
            "recall_at_5": None,
            "correct_refusal": None,
            "time_seconds": None,
            "status": "pending",
            "error": "",
            "top20": [],
            "top5": [],
        }

        if question.get("_input_error"):
            row["status"] = "failed"
            row["error"] = str(question["_input_error"])
            rows.append(row)
            continue
        if not isinstance(text, str) or not text.strip():
            row["status"] = "skipped"
            row["error"] = "Question is blank; fill in the template question."
            rows.append(row)
            continue
        if question.get("answerable") is not True and question.get("answerable") is not False:
            row["status"] = "skipped"
            row["error"] = "Set answerable to true or false."
            rows.append(row)
            continue

        expected_pages = question.get("expected_pages")
        if not isinstance(expected_pages, list):
            row["status"] = "skipped"
            row["error"] = "expected_pages must be a list of {source, page} objects."
            rows.append(row)
            continue
        if question["answerable"] and not expected_pages:
            row["status"] = "skipped"
            row["error"] = "Add at least one expected source and page before evaluation."
            rows.append(row)
            continue
        try:
            for expected_page in expected_pages:
                _page_key(expected_page)
        except (AttributeError, ValueError) as exc:
            row["status"] = "skipped"
            row["error"] = str(exc)
            rows.append(row)
            continue

        started = time.perf_counter()
        try:
            result = answer_fn(
                text,
                mode=mode,
                reranker=reranker,
                index_dir=index_dir,
            )
            elapsed = time.perf_counter() - started
            top20 = result.get("top20", [])
            top5 = result.get("top5", [])
            actual_answer = str(result.get("answer", ""))
            row.update(
                {
                    "actual_answer": actual_answer,
                    "top20": top20,
                    "top5": top5,
                    "retrieved_pages": [
                        {"source": chunk.get("source"), "page": chunk.get("page")}
                        for chunk in top20
                    ],
                    "time_seconds": elapsed,
                    "status": "completed",
                }
            )
            if question["answerable"]:
                row["recall_at_20"] = calculate_page_recall(expected_pages, top20)
                row["recall_at_5"] = calculate_page_recall(expected_pages, top5)
            else:
                row["correct_refusal"] = actual_answer.strip() == NOT_FOUND
        except Exception as exc:
            row["time_seconds"] = time.perf_counter() - started
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    completed = [row for row in rows if row["status"] == "completed"]
    answerable = [
        row for row in completed
        if row["answerable"] is True and row["recall_at_20"] is not None
    ]
    unanswerable = [row for row in completed if row["answerable"] is False]
    timed = [row["time_seconds"] for row in completed if row["time_seconds"] is not None]

    summary = {
        "question_count": len(rows),
        "completed": len(completed),
        "failed": sum(row["status"] == "failed" for row in rows),
        "skipped": sum(row["status"] == "skipped" for row in rows),
        "answerable_scored": len(answerable),
        "mean_recall_at_20": (
            statistics.mean(row["recall_at_20"] for row in answerable)
            if answerable else None
        ),
        "mean_recall_at_5": (
            statistics.mean(row["recall_at_5"] for row in answerable)
            if answerable else None
        ),
        "unanswerable_scored": len(unanswerable),
        "correct_refusals": sum(row["correct_refusal"] is True for row in unanswerable),
        "correct_refusal_rate": (
            sum(row["correct_refusal"] is True for row in unanswerable) / len(unanswerable)
            if unanswerable else None
        ),
        "mean_time_seconds": statistics.mean(timed) if timed else None,
    }
    return {"summary": summary, "questions": rows}


def save_run(evaluation: dict[str, Any], results_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    saved = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **evaluation,
    }
    (run_dir / "evaluation.json").write_text(
        json.dumps(saved, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    table_path = run_dir / "answers.csv"
    columns = [
        "question_id",
        "category",
        "question",
        "expected_answer",
        "actual_answer",
        "expected_pages",
        "retrieved_pages",
        "recall_at_20",
        "recall_at_5",
        "correct_refusal",
        "time_seconds",
        "status",
        "error",
    ]
    with table_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in evaluation["questions"]:
            writer.writerow(
                {
                    **row,
                    "expected_pages": json.dumps(row["expected_pages"], ensure_ascii=False),
                    "retrieved_pages": json.dumps(row["retrieved_pages"], ensure_ascii=False),
                }
            )
    return run_dir


def _load_run(path: Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "evaluation.json"
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "questions" not in data:
        raise ValueError(f"Not an evaluation run: {path}")
    return data


def compare_runs(first_path: Path, second_path: Path) -> dict[str, Any]:
    first = _load_run(first_path)
    second = _load_run(second_path)
    old_rows = {row["question_id"]: row for row in first["questions"]}
    new_rows = {row["question_id"]: row for row in second["questions"]}
    improved: list[dict[str, str]] = []
    worsened: list[dict[str, str]] = []
    unchanged: list[dict[str, str]] = []

    for question_id in sorted(old_rows.keys() & new_rows.keys()):
        before = old_rows[question_id]
        after = new_rows[question_id]
        changes: dict[str, float | bool] = {}
        better: list[str] = []
        worse: list[str] = []
        for metric in ("recall_at_20", "recall_at_5"):
            old_value, new_value = before.get(metric), after.get(metric)
            if isinstance(old_value, (int, float)) and isinstance(new_value, (int, float)):
                changes[metric] = new_value - old_value
                if new_value > old_value:
                    better.append(metric)
                elif new_value < old_value:
                    worse.append(metric)
        old_refusal, new_refusal = before.get("correct_refusal"), after.get("correct_refusal")
        if isinstance(old_refusal, bool) and isinstance(new_refusal, bool):
            changes["correct_refusal"] = new_refusal
            if new_refusal and not old_refusal:
                better.append("correct_refusal")
            elif old_refusal and not new_refusal:
                worse.append("correct_refusal")
        old_time, new_time = before.get("time_seconds"), after.get("time_seconds")
        if isinstance(old_time, (int, float)) and isinstance(new_time, (int, float)):
            changes["time_seconds"] = new_time - old_time
            if new_time < old_time:
                better.append("faster")
            elif new_time > old_time:
                worse.append("slower")

        item = {"question_id": question_id, "metrics": changes}
        if better:
            improved.append({**item, "changes": better})
        if worse:
            worsened.append({**item, "changes": worse})
        if not better and not worse:
            unchanged.append({**item, "changes": []})

    return {
        "first_run": first.get("run_id", str(first_path)),
        "second_run": second.get("run_id", str(second_path)),
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
        "only_in_first": sorted(old_rows.keys() - new_rows.keys()),
        "only_in_second": sorted(new_rows.keys() - old_rows.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate AeroCite question sets")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_FILE)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--reranker", choices=["on", "off"], default="on")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("RUN1", "RUN2"))
    args = parser.parse_args()

    if args.compare:
        try:
            comparison = compare_runs(*args.compare)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        compare_dir = args.results_dir / "comparisons"
        compare_dir.mkdir(parents=True, exist_ok=True)
        output = compare_dir / f"comparison-{uuid.uuid4().hex[:8]}.json"
        output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(json.dumps(comparison, indent=2))
        print(f"Saved comparison: {output}")
        return 0

    try:
        questions = load_questions(args.questions)
    except OSError as exc:
        parser.error(str(exc))
    if not questions:
        parser.error(f"No questions found in {args.questions}")

    evaluation = evaluate_questions(
        questions,
        mode=args.mode,
        reranker=args.reranker == "on",
    )
    run_dir = save_run(evaluation, args.results_dir)
    print(json.dumps(evaluation["summary"], indent=2))
    print(f"Saved answer table and full scores to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
