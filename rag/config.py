"""Project limits and local model settings. Configure via environment variables."""
from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100
MAX_CHARS = 250_000
MAX_CHUNKS = 5000
MAX_FILES = 40
MAX_TOTAL_CHARS = 1_000_000

@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("RAG_DATA_DIR", str(ROOT / "data"))).expanduser().resolve()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    llm_model: str = os.getenv("LLM_MODEL", "llama3")
    judge_model: str = os.getenv("JUDGE_MODEL", "llama3")
    tesseract_cmd: str = os.getenv("TESSERACT_CMD", "tesseract")
    offline_models: bool = os.getenv("OFFLINE_MODELS", "0") == "1"
    device: str = "cpu"

    @property
    def cache_dir(self):
        return self.data_dir / "vectors"
