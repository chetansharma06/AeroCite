from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage"
CHUNKS_FILE = STORAGE_DIR / "chunks.jsonl"

TARGET_CHUNK_TOKENS = 350
MAX_CHUNK_TOKENS = 400
MIN_CHUNK_TOKENS = 300
CHUNK_OVERLAP_TOKENS = 60

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SEARCH_INDEX_DIR = STORAGE_DIR / "search_index"
EMBEDDINGS_FILE = SEARCH_INDEX_DIR / "embeddings.npy"
BM25_FILE = SEARCH_INDEX_DIR / "bm25.pkl"
METADATA_FILE = SEARCH_INDEX_DIR / "metadata.json"
TRACES_DIR = STORAGE_DIR / "traces"
ANSWER_PROMPT_FILE = PROJECT_ROOT / "prompts" / "answer.txt"
