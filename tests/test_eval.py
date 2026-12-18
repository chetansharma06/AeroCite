import json

from eval import calculate_page_recall, compare_runs, evaluate_questions, save_run
from oracle import run_oracle


def test_page_recall_on_small_example():
    expected = [
        {"source": "manual.pdf", "page": 2},
        {"source": "manual.pdf", "page": 5},
    ]
    retrieved = [
        {"source": "manual.pdf", "page": 2},
        {"source": "manual.pdf", "page": 9},
    ]
    assert calculate_page_recall(expected, retrieved) == 0.5


def test_not_answerable_questions_are_scored_separately():
    questions = [
        {
            "question_id": "na-1",
            "category": "not_answerable",
            "question": "What is the color of the aircraft?",
            "answerable": False,
            "expected_pages": [],
        }
    ]
    evaluation = evaluate_questions(
        questions,
        answer_fn=lambda *_args, **_kwargs: {
            "answer": "Not found in the documents",
            "top20": [],
            "top5": [],
        },
    )
    row = evaluation["questions"][0]
    assert row["correct_refusal"] is True
    assert row["recall_at_20"] is None
    assert row["recall_at_5"] is None
    assert evaluation["summary"]["unanswerable_scored"] == 1
    assert evaluation["summary"]["correct_refusals"] == 1
    assert evaluation["summary"]["correct_refusal_rate"] == 1.0
    assert evaluation["summary"]["answerable_scored"] == 0


def test_question_failure_does_not_stop_run():
    questions = [
        {
            "question_id": "q1",
            "question": "First question",
            "answerable": True,
            "expected_pages": [{"source": "manual.pdf", "page": 1}],
        },
        {
            "question_id": "q2",
            "question": "Second question",
            "answerable": True,
            "expected_pages": [{"source": "manual.pdf", "page": 1}],
        },
    ]

    def answer_fn(question, **_kwargs):
        if question == "First question":
            raise RuntimeError("simulated failure")
        chunk = {"source": "manual.pdf", "page": 1}
        return {"answer": "Evidence [manual.pdf, page 1]", "top20": [chunk], "top5": [chunk]}

    evaluation = evaluate_questions(questions, answer_fn=answer_fn)
    assert [row["status"] for row in evaluation["questions"]] == ["failed", "completed"]
    assert evaluation["summary"]["failed"] == 1
    assert evaluation["summary"]["completed"] == 1
    assert evaluation["questions"][1]["recall_at_20"] == 1.0


def test_compare_runs_lists_improvements_and_regressions(tmp_path):
    first = {
        "run_id": "first",
        "questions": [
            {
                "question_id": "q1",
                "recall_at_20": 0.5,
                "recall_at_5": 0.0,
                "correct_refusal": None,
                "time_seconds": 2.0,
                "expected_pages": [{"source": "manual.pdf", "page": 1}],
                "retrieved_pages": [],
            }
        ],
    }
    second = {
        "run_id": "second",
        "questions": [
            {
                "question_id": "q1",
                "recall_at_20": 1.0,
                "recall_at_5": 0.0,
                "correct_refusal": None,
                "time_seconds": 3.0,
                "expected_pages": [{"source": "manual.pdf", "page": 1}],
                "retrieved_pages": [],
            }
        ],
    }
    first_dir = save_run({"summary": {}, "questions": first["questions"]}, tmp_path)
    second_dir = save_run({"summary": {}, "questions": second["questions"]}, tmp_path)
    (first_dir / "evaluation.json").write_text(
        json.dumps(first),
        encoding="utf-8",
    )
    (second_dir / "evaluation.json").write_text(
        json.dumps(second),
        encoding="utf-8",
    )

    comparison = compare_runs(first_dir, second_dir)
    assert "recall_at_20" in comparison["improved"][0]["changes"]
    assert "slower" in comparison["worsened"][0]["changes"]


def test_oracle_sends_only_correct_passage_three_times(tmp_path):
    question = {
        "question_id": "oracle-1",
        "question": "Who has authority?",
        "answerable": True,
        "oracle_passage": "Only this source passage.",
        "oracle_source": "manual.pdf",
        "oracle_page": 4,
    }
    prompts = []

    def fake_model(prompt):
        prompts.append(prompt)
        return "The pilot in command [manual.pdf, page 4]"

    prompt_file = tmp_path / "answer.txt"
    prompt_file.write_text(
        "Question: {question}\nEvidence: {evidence}",
        encoding="utf-8",
    )
    result = run_oracle(question, model_caller=fake_model, prompt_path=prompt_file)

    assert len(prompts) == 3
    assert prompts[0] == prompts[1] == prompts[2]
    assert "Only this source passage." in prompts[0]
    assert "not present" not in prompts[0]
    assert result["answers"] == ["The pilot in command [manual.pdf, page 4]"] * 3
