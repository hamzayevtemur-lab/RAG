"""
Agentic Multi-Hop RAG Configuration.
Hyperparameters for ReAct Agent, Tool Registry,
Scratchpad Memory, and Iteration Limits.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class AgenticRAGConfig:
    # ── Shared Data Directory & Database ──────────────────
    data_dir: Path = Path(__file__).resolve().parent.parent / "data"
    db_path: Path = Path(__file__).resolve().parent.parent / "data" / "nvidia_financials.db"

    # ── Models ───────────────────────────────────────────
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "gemini-3.1-flash-lite"
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")


    # ── Agent Autonomous Loop Controls ───────────────────
    max_agent_hops: int = 5      # Maximum ReAct hops before forcing synthesis
    vector_top_k: int = 3        # Number of chunks retrieved per vector_search tool call
    graph_max_hops: int = 2      # BFS traversal depth for graph_search tool
    web_port: int = 8004         # Dedicated port for Agentic RAG UI


config = AgenticRAGConfig()
