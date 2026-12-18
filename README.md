# AeroCite PDF ingestion

Step 1 of the AeroCite RAG project reads public FAA aviation PDFs and creates
page-aware text chunks.

## Setup

Python 3.11 is the target runtime.

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

Copy PDF files into `data/`, then run:

```powershell
python ingest.py
```

The output is written to `storage/chunks.jsonl`. Pages without extractable text
are printed as warnings. A blank PDF or broken PDF raises a clear error.

The project includes `data/FAA-PHAK-Glossary.pdf`, downloaded from the FAA's
[Pilot's Handbook of Aeronautical Knowledge glossary](https://www.faa.gov/regulationspolicies/handbooksmanuals/aviation/phak/glossary).
For ready-to-try questions grounded in that document, see
`sample_questions.jsonl`.

## Tests

```powershell
pytest -q
```

## Search index

Build the local embedding and BM25 index after creating `storage/chunks.jsonl`:

```powershell
python index.py
python retrieve.py "Who is responsible for aircraft operations?" --mode hybrid --reranker on
```

Search modes are `vector`, `bm25`, or `hybrid`. Pass `--reranker off` to skip
cross-encoder reranking.

## Run the API and web page from a fresh copy

Run these commands in PowerShell from the project directory. Put at least one
FAA PDF in `data/` before building the index.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python ingest.py
python index.py
Copy-Item .env.example .env
# Open .env and set LLM_API_KEY to a newly rotated Gemini API key.
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` for the research interface. It includes hybrid,
vector, and BM25 modes; an evidence-only source explorer; answer copying;
local recent-question history; citation summaries; retrieved-passage score cards;
and trace links. The API provides `GET /health`, `POST /ask`, `POST /search`,
and `GET /trace/{id}`. `POST /search` performs retrieval only, without calling
the LLM. Answers use retrieved document chunks only and are written to
`storage/traces/<id>.json`.
The app loads `.env` from the project folder. Never commit `.env`; it is ignored
by Git.

## Evaluate retrieval and answers

Fill in each `question` in `questions.jsonl`. For answerable questions, supply
the expected answer and every relevant page as a `{ "source": "file.pdf",
"page": 12 }` object. Keep `expected_pages` empty for the two explicitly
not-answerable questions. The template includes the requested question mix;
it contains no invented answers or page labels.

Run an evaluation after `data/`, the index, and the LLM environment variables
are ready:

```powershell
python eval.py --mode hybrid --reranker on
```

Each run is saved under `results/<run-id>/evaluation.json` and `answers.csv`.
The summary reports recall@20, recall@5, correct refusal rate, and mean time.
Per-question errors are saved and do not stop later questions. The CSV places
your expected answer beside the model's actual answer for manual review.

To compare two run directories and save a report of metric improvements and
regressions:

```powershell
python eval.py --compare results/<run-id-1> results/<run-id-2>
```

For an oracle check, fill `oracle_passage`, `oracle_source`, and `oracle_page`
on an answerable question using only its correct passage, then run:

```powershell
python oracle.py --question-id direct-01
```

The oracle sends that passage alone through the regular answer prompt three
times and saves all three outputs under `results/oracle/`.
