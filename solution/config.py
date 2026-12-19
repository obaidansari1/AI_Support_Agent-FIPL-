from __future__ import annotations

import os
import logging
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve the repository .env, not only an arbitrary launch directory. This runs
# before Settings is instantiated by any CLI command.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
logging.getLogger(__name__).debug("Environment configuration loaded; provider=%s", os.getenv("LLM_PROVIDER", "offline"))


@dataclass(frozen=True)
class Settings:
    index_dir: Path = Path(os.getenv("INDEX_DIR", "index"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    llm_provider: str = os.getenv("LLM_PROVIDER", "offline").lower()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    timeout_seconds: float = float(os.getenv("LLM_TIMEOUT", os.getenv("LLM_TIMEOUT_SECONDS", "8")))
    input_price_per_million: float = float(os.getenv("LLM_INPUT_PRICE_PER_MILLION", "0.17"))
    output_price_per_million: float = float(os.getenv("LLM_OUTPUT_PRICE_PER_MILLION", "0.36"))
    rrf_bm25_weight: float = float(os.getenv("RRF_BM25_WEIGHT", "1.0"))
    rrf_semantic_weight: float = float(os.getenv("RRF_SEMANTIC_WEIGHT", "0.8"))
    candidate_name: str = os.getenv("CANDIDATE_NAME", "Obaid Ansari")
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid").lower()

    @property
    def embedding_cache_dir(self) -> Path:
        return self.index_dir / "models" / "all-MiniLM-L6-v2"
