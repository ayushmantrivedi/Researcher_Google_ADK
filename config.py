"""Centralized configuration for the Outer-DAG + MeTTa Recursive-Audit research system."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv


PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
QDRANT_DIR = DATA_DIR / "qdrant"
DB_PATH = DATA_DIR / "research.db"
LEARNED_RULES_PATH = DATA_DIR / "learned_policy.metta"
METTA_DIR = PACKAGE_DIR / "metta"


def ensure_environment_loaded() -> None:
    """Load environment variables from research_system/.env or sibling ADK starter .env files."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    candidates = [
        PACKAGE_DIR / ".env",
        WORKSPACE_DIR / ".env",
        WORKSPACE_DIR / "budbak_bot" / ".env",
        WORKSPACE_DIR / "google_search" / ".env",
    ]
    for env_path in candidates:
        if env_path.is_file():
            # Preserve explicit env vars; allow local .env to fill missing keys like GOOGLE_API_KEY.
            load_dotenv(env_path, override=False)


def ensure_data_dirs() -> None:
    """Create local persistence directories for SQLite, artifacts, and embedded Qdrant."""
    for directory in (DATA_DIR, ARTIFACTS_DIR, QDRANT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ResearchConfig:
    """Hardware-calibrated settings for 7.42 GB usable RAM and free-tier rate limits."""

    # Model routing
    gemini_primary_model: str = field(
        default_factory=lambda: os.getenv("ADK_GEMINI_MODEL", "gemini-3.5-flash")
    )
    gemini_secondary_model: str = field(
        default_factory=lambda: os.getenv("ADK_GEMINI_SECONDARY_MODEL", "gemini-3.5-flash-lite")
    )
    gemini_free_rpm_cap: int = field(
        default_factory=lambda: int(os.getenv("ADK_GEMINI_FREE_RPM", "4"))
    )
    groq_worker_model: str = field(
        default_factory=lambda: os.getenv("ADK_GROQ_MODEL", "groq/llama-3.3-70b-versatile")
    )
    ollama_fallback_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_FALLBACK_MODEL", "ollama_chat/phi3:mini")
    )
    ollama_api_base: str = field(
        default_factory=lambda: os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    )

    # Concurrency & bounded audit cycle limits
    max_parallel_workers: int = 3
    max_audit_rounds: int = 3
    max_audit_depth: int = 5
    max_model_calls_per_run: int = 45

    # Token & TPM safety (protects Groq ~8k TPM and free-tier quotas)
    max_chunk_tokens: int = 1800
    top_k_rag_chunks: int = 5
    top_k_web_results: int = 5
    search_cache_ttl_hours: int = 24

    # MeTTa self-updating rule persistence
    persist_learned_rules: bool = field(
        default_factory=lambda: os.getenv("ADK_RESEARCH_PERSIST_RULES", "false").lower() == "true"
    )

    # Embeddings (runs locally on CPU in ~150 MB RAM)
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    enable_mcp_tools: bool = field(
        default_factory=lambda: os.getenv("ADK_ENABLE_MCP_TOOLS", "false").lower() == "true"
    )
