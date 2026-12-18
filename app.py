import json
import re
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from answer import AnswerError, answer_question
from config import SEARCH_INDEX_DIR, TRACES_DIR
from retrieve import RetrievalError, retrieve


TRACE_ID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    reranker: bool = True


AnswerHandler = Callable[..., dict[str, Any]]
SearchHandler = Callable[..., dict[str, list[dict[str, Any]]]]


def create_app(
    answer_handler: AnswerHandler = answer_question,
    search_handler: SearchHandler = retrieve,
) -> FastAPI:
    application = FastAPI(title="AeroCite API", version="1.1")
    application.state.answer_handler = answer_handler
    application.state.search_handler = search_handler

    @application.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "research.html")

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question cannot be empty")

        try:
            return application.state.answer_handler(
                request.question,
                mode=request.mode,
                reranker=request.reranker,
                index_dir=SEARCH_INDEX_DIR,
                traces_dir=TRACES_DIR,
            )
        except AnswerError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/search")
    def search(request: AskRequest) -> dict[str, list[dict[str, Any]]]:
        """Return retrieval evidence without sending a prompt to the LLM."""
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question cannot be empty")
        try:
            return application.state.search_handler(
                request.question,
                mode=request.mode,
                reranker=request.reranker,
                index_dir=SEARCH_INDEX_DIR,
            )
        except RetrievalError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/trace/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        if not TRACE_ID_RE.fullmatch(trace_id):
            raise HTTPException(status_code=404, detail="Trace not found")

        trace_path = Path(TRACES_DIR) / f"{trace_id}.json"
        if not trace_path.is_file():
            raise HTTPException(status_code=404, detail="Trace not found")
        try:
            with trace_path.open("r", encoding="utf-8") as handle:
                trace = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=404, detail="Trace not found") from exc
        return trace

    return application


app = create_app()
