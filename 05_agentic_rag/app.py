"""
FastAPI Server for Agentic Multi-Hop RAG.
Exposes REST endpoints with full ReAct reasoning trace (Thought -> Action -> Observation)
and serves the interactive dashboard on Port 8004.
"""


from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import config
from pipeline import AgenticRAGPipeline
from agent import AgentExecutionResult

app = FastAPI(title="Agentic Multi-Hop RAG Explorer")

# Initialize pipeline once on server startup
pipeline = AgenticRAGPipeline(config)

# Serve static directory (HTML, CSS, JS)
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")



class QueryRequest(BaseModel):
    question: str


class HopItem(BaseModel):
    hop_number: int
    thought: str
    action_tool: str
    action_args: str
    observation: str


class AgenticQueryResponse(BaseModel):
    question: str
    final_answer: str
    total_hops: int
    tools_used: list[str]
    hops: list[HopItem]



@app.get("/")
def serve_index():
    index_file = static_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(index_file)


@app.get("/api/info")
def get_info():
    """Return pipeline configuration, tools, and agent parameters."""
    return {
        "rag_type": "05_agentic_rag",
        "llm_model": config.llm_model,
        "embedding_model": config.embedding_model,
        "max_agent_hops": config.max_agent_hops,
        "tools": [
            {"name": "sql_database_query", "description": "Deterministic SQL queries on SEC financial & compensation tables."},
            {"name": "vector_search", "description": "Dense semantic search over SEC filings and technical guides."},
            {"name": "graph_search", "description": "Multi-hop entity traversal across suppliers, foundries, and partners."},
            {"name": "calculator", "description": "Exact mathematical evaluation for percentages, ratios, and margins."}
        ],
        "port": config.web_port
    }


@app.post("/api/query", response_model=AgenticQueryResponse)
def query_endpoint(req: QueryRequest):
    
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result: AgentExecutionResult = pipeline.query(question, show_details=False)

        hop_items = [
            HopItem(
                hop_number=h.hop_number,
                thought=h.thought,
                action_tool=h.action_tool,
                action_args=h.action_args,
                observation=h.observation
            )
            for h in result.hops
        ]

        return AgenticQueryResponse(
            question=result.question,
            final_answer=result.final_answer,
            total_hops=result.total_hops,
            tools_used=result.tools_used,
            hops=hop_items
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agentic RAG Pipeline Error: {str(e)}")



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=config.web_port, reload=False)