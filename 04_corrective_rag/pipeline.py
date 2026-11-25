"""
Corrective RAG (CRAG) & Self-RAG Pipeline.
Coordinates Document Retrieval -> Grading -> Self-Correction / Query Rewriting
-> Refined Knowledge Synthesis -> Faithfulness & Hallucination Auditing.
"""

from dataclasses import dataclass
from config import CorrectiveRAGConfig
from retriever import CorpusRetriever, RetrievedChunk
from grader import DocumentGrader, GradedDocument, GradingReport, DocumentGrade
from rewriter import QueryRewriter, RewriteResult
from synthesizer import CorrectiveSynthesizer, SynthesisOutput
from auditor import FaithfulnessAuditor, AuditReport


@dataclass
class CorrectiveQueryResult:
    question: str
    active_query: str
    correction_triggered: bool
    rewrite_info: RewriteResult | None
    initial_chunks: list[RetrievedChunk]
    grading_report: GradingReport
    evidence_markdown: str
    answer: str
    audit_report: AuditReport
    is_out_of_domain: bool




class CorrectiveRAGPipeline:
    """Master pipeline executing the Self-Correcting RAG loop."""

    def __init__(self, config: CorrectiveRAGConfig):
        self.config=config

        print("\n" + "=" * 60)
        print("INITIALIZING CORRECTIVE RAG (CRAG) & SELF-RAG SYSTEM")
        print("=" * 60)

        self.retriever = CorpusRetriever(model_name=config.embedding_model)
        self.grader = DocumentGrader(api_key=config.gemini_api_key, model_name=config.llm_model)
        self.rewriter = QueryRewriter(api_key=config.gemini_api_key, model_name=config.llm_model)
        self.synthesizer = CorrectiveSynthesizer(api_key=config.gemini_api_key, model_name=config.llm_model)
        self.auditor = FaithfulnessAuditor(api_key=config.gemini_api_key, model_name=config.llm_model)

    
    def index(self):
        """Index the enterprise corpus into vector space."""
        print("\n" + "=" * 60)
        print("INDEXING CORPUS FOR CORRECTIVE RETRIEVAL")
        print("=" * 60)

        self.retriever.index_corpus(
            data_dir=self.config.data_dir,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )

        print("[CorrectiveRAGPipeline] Corpus ready.")
        print("=" * 60)

    
    def query(self, question: str, show_details: bool=True)->CorrectiveQueryResult:
        """Execute the self-reflective corrective retrieval & audit cycle."""
        if show_details:
            print(f"\n{'─' * 60}")
            print(f"[Question] {question}")
            print(f"{'─' * 60}")

        # ── Step 1: Initial Retrieval ────────────────────────
        initial_candidates = self.retriever.retrieve(question, top_k=self.config.retrieval_top_k)
        if show_details:
            print(f"[Retriever] Retrieved {len(initial_candidates)} candidate chunks.")


        # ── Step 2: Document Relevance Grading ───────────────
        grading_report = self.grader.grade_documents(question, initial_candidates)
        if show_details:
            print(f"[Grader] Result: {grading_report.relevant_count} Relevant | {grading_report.irrelevant_count} Irrelevant (Action: {grading_report.action})")

        active_query = question
        correction_triggered = False
        rewrite_result: RewriteResult | None = None
        effective_docs = grading_report.graded_documents

        # ── Step 3: Corrective Loop (Query Rewriting) ─────────
        if grading_report.action == "REWRITE_AND_RETRY":
            correction_triggered = True
            if show_details:
                print("\n[CRAG Trigger] Zero relevant chunks detected! Triggering Query Rewriter...")
            
            rewrite_result = self.rewriter.rewrite_query(question)
            active_query = rewrite_result.rewritten_query
            if show_details:
                print(f"[QueryRewriter] Rewritten Query: '{active_query}'")
                print(f"[QueryRewriter] Strategy: {rewrite_result.strategy_explanation}")

            # Re-retrieval pass
            secondary_candidates = self.retriever.retrieve(active_query, top_k=self.config.retrieval_top_k)
            secondary_report = self.grader.grade_documents(active_query, secondary_candidates)
            grading_report = secondary_report
            effective_docs = secondary_report.graded_documents

            if show_details:
                print(f"[Secondary Grader] Result: {grading_report.relevant_count} Relevant | {grading_report.irrelevant_count} Irrelevant")

            
        # ── Step 4: Grounded Synthesis with Knowledge Refinement
        synth_output: SynthesisOutput = self.synthesizer.synthesize(
            question=question,
            graded_docs=effective_docs
        )

        # ── Step 5: Hallucination & Faithfulness Audit ────────
        audit_report: AuditReport = self.auditor.audit(
            question=question,
            answer=synth_output.answer,
            evidence_docs=synth_output.evidence_used
        )

        if show_details:
            print(f"\n[Auditor] Verdict: {audit_report.verdict}")
            print(f"[Auditor] Faithfulness: {audit_report.faithfulness_score * 100:.1f}% | Relevance: {audit_report.answer_relevance_score * 100:.1f}%")
            print(f"\n[Answer]\n{synth_output.answer}\n")



        return CorrectiveQueryResult(
            question=question,
            active_query=active_query,
            correction_triggered=correction_triggered,
            rewrite_info=rewrite_result,
            initial_chunks=initial_candidates,
            grading_report=grading_report,
            evidence_markdown=synth_output.evidence_markdown,
            answer=synth_output.answer,
            audit_report=audit_report,
            is_out_of_domain=synth_output.is_out_of_domain
        )




