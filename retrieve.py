import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from config import (
    EMBEDDINGS_FILE,
    EMBEDDING_MODEL,
    BM25_FILE,
    METADATA_FILE,
    RERANKER_MODEL,
    SEARCH_INDEX_DIR,
)
from index import tokenize


class RetrievalError(RuntimeError):
    pass


def reciprocal_rank_fusion(
    rankings: Iterable[list[tuple[int, float]]],
    limit: int = 20,
    k: int = 60,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, (position, _score) in enumerate(ranking):
            scores[position] = scores.get(position, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]


class Retriever:
    def __init__(
        self,
        index_dir: Path = SEARCH_INDEX_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
        embedding_encoder: Any = None,
        reranker: Any = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.embedding_encoder = embedding_encoder
        self.reranker = reranker
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: Any = None
        self._load()

    def _load(self) -> None:
        embeddings_file = self.index_dir / "embeddings.npy"
        bm25_file = self.index_dir / "bm25.pkl"
        metadata_file = self.index_dir / "metadata.json"
        missing = [
            str(path)
            for path in (embeddings_file, bm25_file, metadata_file)
            if not path.exists()
        ]
        if missing:
            raise RetrievalError(
                "Search index is missing required files: " + ", ".join(missing)
            )

        try:
            self.embeddings = np.load(embeddings_file, allow_pickle=False)
            with bm25_file.open("rb") as handle:
                self.bm25 = pickle.load(handle)
            with metadata_file.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except Exception as exc:
            raise RetrievalError(f"Could not load search index: {exc}") from exc

        self.chunks = metadata.get("chunks", [])
        if not self.chunks:
            raise RetrievalError("Search index contains no chunks")
        if self.embeddings.shape[0] != len(self.chunks):
            raise RetrievalError("Search index embeddings and metadata do not match")

    def _vector_search(self, question: str, limit: int = 20) -> list[tuple[int, float]]:
        if self.embedding_encoder is None:
            from sentence_transformers import SentenceTransformer

            self.embedding_encoder = SentenceTransformer(self.embedding_model)

        question_embedding = self.embedding_encoder.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        similarities = self.embeddings @ question_embedding
        positions = np.argsort(-similarities)[:limit]
        return [(int(position), float(similarities[position])) for position in positions]

    def _bm25_search(self, question: str, limit: int = 20) -> list[tuple[int, float]]:
        scores = np.asarray(self.bm25.get_scores(tokenize(question)), dtype=np.float64)
        positions = np.argsort(-scores)[:limit]
        return [(int(position), float(scores[position])) for position in positions]

    def retrieve(
        self,
        question: str,
        mode: str = "hybrid",
        reranker: bool = True,
    ) -> dict[str, list[dict[str, Any]]]:
        question = question.strip()
        if not question:
            raise RetrievalError("Question cannot be empty")
        if mode not in {"vector", "bm25", "hybrid"}:
            raise RetrievalError("Search mode must be vector, bm25 or hybrid")

        vector_results: list[tuple[int, float]] = []
        bm25_results: list[tuple[int, float]] = []

        if mode in {"vector", "hybrid"}:
            vector_results = self._vector_search(question)
        if mode in {"bm25", "hybrid"}:
            bm25_results = self._bm25_search(question)

        if mode == "vector":
            fused = vector_results
            stage_scores = {"vector": {position: score for position, score in vector_results}}
        elif mode == "bm25":
            fused = bm25_results
            stage_scores = {"bm25": {position: score for position, score in bm25_results}}
        else:
            fused = reciprocal_rank_fusion([vector_results, bm25_results], limit=20)
            stage_scores = {
                "vector": {position: score for position, score in vector_results},
                "bm25": {position: score for position, score in bm25_results},
            }

        top20: list[dict[str, Any]] = []
        for position, stage_score in fused:
            chunk = self.chunks[position]
            top20.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "vector_score": stage_scores["vector"].get(position) if "vector" in stage_scores else None,
                    "bm25_score": stage_scores["bm25"].get(position) if "bm25" in stage_scores else None,
                    "rrf_score": stage_score if mode == "hybrid" else None,
                    "reranker_score": None,
                }
            )

        candidates = top20[:20]
        if reranker:
            if self.reranker is None:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(self.reranker_model)
            pairs = [(question, result["text"]) for result in candidates]
            reranker_scores = self.reranker.predict(pairs)
            for result, score in zip(candidates, reranker_scores):
                result["reranker_score"] = float(score)
            candidates = sorted(
                candidates,
                key=lambda result: result["reranker_score"],
                reverse=True,
            )

        top5 = candidates[:5]
        return {"top20": top20, "top5": top5}


def retrieve(
    question: str,
    mode: str = "hybrid",
    reranker: bool = True,
    index_dir: Path = SEARCH_INDEX_DIR,
    embedding_encoder: Any = None,
    reranker_model: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    retriever = Retriever(
        index_dir=index_dir,
        embedding_encoder=embedding_encoder,
        reranker=reranker_model,
    )
    return retriever.retrieve(question, mode=mode, reranker=reranker)


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the AeroCite chunk index")
    parser.add_argument("question", nargs="?", help="Question to search for")
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--reranker", choices=["on", "off"], default="on")
    parser.add_argument("--index-dir", type=Path, default=SEARCH_INDEX_DIR)
    args = parser.parse_args()

    question = args.question or input("Question: ")
    try:
        results = retrieve(
            question,
            mode=args.mode,
            reranker=args.reranker == "on",
            index_dir=args.index_dir,
        )
    except RetrievalError as exc:
        parser.error(str(exc))

    print("\nTOP 20")
    for rank, result in enumerate(results["top20"], start=1):
        print(
            f"{rank}. {result['source']} page {result['page']} "
            f"chunk={result['chunk_id']} rrf={result['rrf_score']} "
            f"vector={result['vector_score']} bm25={result['bm25_score']}"
        )

    print("\nTOP 5")
    for rank, result in enumerate(results["top5"], start=1):
        print(
            f"{rank}. {result['source']} page {result['page']} "
            f"chunk={result['chunk_id']} rerank={result['reranker_score']} "
            f"text={result['text'][:300].replace(chr(10), ' ')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
