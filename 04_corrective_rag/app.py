"""
FastAPI Server for Corrective RAG (CRAG) & Self-RAG.
Exposes REST endpoints with full retrieval grading and hallucination audit trails.
Runs on Port 8003.
"""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import config
from pipeline import CorrectiveRAGPipeline, CorrectiveQueryResult

app = FastAPI(title="Corrective RAG & Self-RAG Explorer")



# Initialize and index pipeline once on server startup
pipeline = CorrectiveRAGPipeline(config)
pipeline.index()



# Serve static directory (HTML, CSS, JS)
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


class QueryRequest(BaseModel):
    question: str

class DocumentGradeItem(BaseModel):
    source: str
    grade: str
    confidence: float
    reasoning: str
    refined_facts: str

class CorrectiveQueryResponse(BaseModel):
    question: str
    active_query: str
    correction_triggered: bool
    rewrite_strategy: str
    relevant_count: int
    irrelevant_count: int
    grading_action: str
    graded_documents: list[DocumentGradeItem]
    faithfulness_score: float
    relevance_score: float
    audit_verdict: str
    audit_explanation: str
    evidence_markdown: str
    answer: str
    is_out_of_domain: bool



@app.get("/")
def serve_index():
    index_file = static_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found.")

    return FileResponse(index_file)


@app.get("/api/info")
def get_info():
    """Return pipeline configuration and active evaluation parameters."""
    return {
        "rag_type": "04_corrective_rag",
        "embedding_model": config.embedding_model,
        "llm_model": config.llm_model,
        "total_chunks": len(pipeline.retriever.chunks),
        "retrieval_top_k": config.retrieval_top_k,
        "features": [
            "Document Relevance Grader",
            "Automated Query Rewriter",
            "Knowledge Refinement (Noise Stripper)",
            "Hallucination & Faithfulness Auditor (Self-RAG)",
            "Out-of-Domain Guardrail"
        ],
        "port": config.web_port
    }




@app.post("/api/query", response_model=CorrectiveQueryResponse)
def query_endpoint(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result: CorrectiveQueryResult = pipeline.query(question, show_details=False)
        graded_items = [
            DocumentGradeItem(
                source=d.chunk.source_file,
                grade=d.grade.value,
                confidence=d.confidence,
                reasoning=d.reasoning,
                refined_facts=d.refined_facts
            )
            for d in result.grading_report.graded_documents
        ]

        rewrite_strat = (
            result.rewrite_info.strategy_explanation
            if result.rewrite_info
            else "None (Initial retrieval passed relevance evaluation)"
        )

        return CorrectiveQueryResponse(
            question=result.question,
            active_query=result.active_query,
            correction_triggered=result.correction_triggered,
            rewrite_strategy=rewrite_strat,
            relevant_count=result.grading_report.relevant_count,
            irrelevant_count=result.grading_report.irrelevant_count,
            grading_action=result.grading_report.action,
            graded_documents=graded_items,
            faithfulness_score=result.audit_report.faithfulness_score,
            relevance_score=result.audit_report.answer_relevance_score,
            audit_verdict=result.audit_report.verdict,
            audit_explanation=result.audit_report.explanation,
            evidence_markdown=result.evidence_markdown,
            answer=result.answer,
            is_out_of_domain=result.is_out_of_domain
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Corrective RAG Pipeline Error: {str(e)}")


        
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=config.web_port, reload=False)