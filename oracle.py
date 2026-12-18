import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from answer import build_prompt, load_answer_prompt
from config import ANSWER_PROMPT_FILE
from eval import DEFAULT_QUESTIONS_FILE, DEFAULT_RESULTS_DIR, load_questions
from llm import call_openai_compatible


def oracle_prompt(
    question_record: dict[str, Any],
    prompt_path: Path = ANSWER_PROMPT_FILE,
) -> str:
    question = question_record.get("question")
    passage = question_record.get("oracle_passage")
    source = question_record.get("oracle_source")
    page = question_record.get("oracle_page")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be filled in before running the oracle")
    if question_record.get("answerable") is not True:
        raise ValueError("The oracle requires an answerable question")
    if not isinstance(passage, str) or not passage.strip():
        raise ValueError("oracle_passage must contain the correct passage")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("oracle_source must identify the passage file")
    if not isinstance(page, int) or page < 1:
        raise ValueError("oracle_page must be a positive page number")

    evidence = [
        {
            "chunk_id": "oracle-correct-passage",
            "source": source,
            "page": page,
            "text": passage,
        }
    ]
    return build_prompt(
        question.strip(),
        evidence,
        load_answer_prompt(prompt_path),
    )


def run_oracle(
    question_record: dict[str, Any],
    model_caller: Callable[[str], str] = call_openai_compatible,
    prompt_path: Path = ANSWER_PROMPT_FILE,
) -> dict[str, Any]:
    prompt = oracle_prompt(question_record, prompt_path)
    answers = [model_caller(prompt) for _ in range(3)]
    return {
        "question_id": question_record.get("question_id"),
        "question": question_record["question"],
        "oracle_source": question_record["oracle_source"],
        "oracle_page": question_record["oracle_page"],
        "oracle_passage": question_record["oracle_passage"],
        "final_prompt": prompt,
        "answers": answers,
        "model": os.getenv("LLM_MODEL", ""),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask the model three times using only one annotated correct passage"
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_FILE)
    parser.add_argument("--question-id", required=True)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    try:
        questions = load_questions(args.questions)
        question = next(
            item for item in questions
            if item.get("question_id") == args.question_id
        )
        result = run_oracle(question)
    except (OSError, ValueError, StopIteration, KeyError) as exc:
        parser.error(str(exc))

    output_dir = args.results_dir / "oracle"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.question_id}-{uuid.uuid4().hex[:8]}.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for index, text in enumerate(result["answers"], start=1):
        print(f"ORACLE RUN {index}\n{text}\n")
    print(f"Saved oracle responses: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
