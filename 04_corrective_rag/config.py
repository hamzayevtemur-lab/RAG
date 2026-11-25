"""
Corrective RAG (CRAG) & Self-RAG Configuration.
Hyperparameters for Document Grading, Query Rewriting,
Knowledge Refinement, and Hallucination Auditing.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class CorrectiveRAGConfig:
    # ── Shared Data Directory ─────────────────────────────
    data_dir: Path = Path(__file__).resolve().parent.parent / "data"

    # ── Models ───────────────────────────────────────────
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "gemini-3.1-flash-lite"
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    
    # ── Retrieval & Grading Hyperparameters ──────────────
    retrieval_top_k: int = 4
    chunk_size: int = 600
    chunk_overlap: int = 80
    
    # ── Self-Correction Controls ─────────────────────────
    max_correction_attempts: int = 1   # Rewrite query & re-retrieve if initial chunks are poor
    web_port: int = 8003


config = CorrectiveRAGConfig()