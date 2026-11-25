"""
Document Relevance Grader for Corrective RAG.
Evaluates each retrieved chunk independently for factual relevance to the user question
and extracts clean factual statements (Knowledge Refinement).
"""

from enum import Enum
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import json
import re
from google import genai
from retriever import RetrievedChunk


class DocumentGrade(str, Enum):
    RELEVANT = "RELEVANT"
    IRRELEVANT = "IRRELEVANT"


@dataclass
class GradedDocument:
    chunk: RetrievedChunk
    grade: DocumentGrade
    confidence: float
    reasoning: str
    refined_facts: str # Extracted key factual statements (noise stripped)


@dataclass
class GradingReport:
    graded_documents: list[GradedDocument]
    relevant_count: int
    irrelevant_count: int
    overall_confidence: float
    action: str  # "PROCEED_TO_SYNTHESIS", "REWRITE_AND_RETRY"


class DocumentGrader:
    """Evaluates candidate documents and performs knowledge refinement."""

    def __init__(self, api_key: str, model_name: str="gemini-3.1-flash-lite"):
        self.client=genai.Client(api_key=api_key)
        self.model_name=model_name
        print("[DocumentGrader] Initialized.")

    def grade_chunk(self, question: str, chunk: RetrievedChunk)->GradedDocument:
        """Evaluate a single chunk's relevance to the question."""

        prompt = f"""You are an objective document evaluator in a Corrective RAG system.
Evaluate whether the retrieved context contains useful information to answer the user's question.
<question>
{question}
</question>
<retrieved_chunk source="{chunk.source_file}">
{chunk.text}
</retrieved_chunk>
INSTRUCTIONS:
1. Determine if this chunk contains relevant information that helps answer the question.
   - Grade: "RELEVANT" or "IRRELEVANT".
   - Confidence: A float between 0.0 and 1.0.
   - Reasoning: One concise sentence explaining your grading.
2. Knowledge Refinement:
   - If RELEVANT, extract ONLY the exact factual sentences or bullet points that directly answer or inform the question. Discard all unrelated sentences.
   - If IRRELEVANT, leave refined_facts empty ("").
Respond with ONLY valid JSON:
{{
  "grade": "RELEVANT" | "IRRELEVANT",
  "confidence": 0.95,
  "reasoning": "Directly explains Hopper and HBM3e specifications.",
  "refined_facts": "The H200 utilizes 141GB of HBM3e at 4.8 TB/s bandwidth."
}}"""

        try: 
            res=self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )

            raw=res.text.strip()
            cleaned = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()

            data=json.loads(cleaned)

            grade_val=data.get("grade", "IRRELEVANT").upper()
            grade = DocumentGrade.RELEVANT if ("RELEVANT" in grade_val and 
                    "IRRELEVANT" not in grade_val) else DocumentGrade.IRRELEVANT

            confidence=float(data.get("confidence", 0.5))
            reasoning = data.get("reasoning", "Document evaluated by grader.")
            refined_facts = data.get("refined_facts", "").strip()

            if grade == DocumentGrade.RELEVANT and not refined_facts:
                refined_facts = chunk.text

        except Exception as e:
            # Fallback heuristic: token overlap check
            q_tokens = set(re.findall(r"\w+", question.lower())) - {"what", "who", "where", "when", "which", "how", "the", "and", "is", "of", "in"}
            chunk_tokens = set(re.findall(r"\w+", chunk.text.lower()))
            overlap = len(q_tokens & chunk_tokens) / max(len(q_tokens), 1)

            if overlap >= 0.4:
                grade = DocumentGrade.RELEVANT
                confidence = 0.65
                reasoning = f"Heuristic fallback: {overlap*100:.0f}% keyword overlap detected ({e})."
                refined_facts = chunk.text
            else:
                grade = DocumentGrade.IRRELEVANT
                confidence = 0.35
                reasoning = f"Heuristic fallback: insufficient keyword overlap ({e})."
                refined_facts = ""

        return GradedDocument(
            chunk=chunk,
            grade=grade,
            confidence=confidence,
            reasoning=reasoning,
            refined_facts=refined_facts
        )

    
    def grade_documents(self, question: str, chunks: list[RetrievedChunk]) -> GradingReport:
        """Grade all retrieved chunks concurrently in parallel and determine the next corrective action."""
        with ThreadPoolExecutor(max_workers=max(len(chunks), 1)) as executor:
            graded_docs = list(executor.map(lambda c: self.grade_chunk(question, c), chunks))

        relevant_docs = [d for d in graded_docs if d.grade == DocumentGrade.RELEVANT]
        relevant_count = len(relevant_docs)
        irrelevant_count = len(graded_docs) - relevant_count

        avg_conf = (
            sum(d.confidence for d in relevant_docs) / relevant_count
            if relevant_count > 0
            else 0.0
        )

        # Corrective Action Decision Matrix
        if relevant_count >= 1:
            action = "PROCEED_TO_SYNTHESIS"
        else:
            action = "REWRITE_AND_RETRY"


        return GradingReport(
            graded_documents=graded_docs,
            relevant_count=relevant_count,
            irrelevant_count=irrelevant_count,
            overall_confidence=round(avg_conf, 3),
            action=action
        )


    