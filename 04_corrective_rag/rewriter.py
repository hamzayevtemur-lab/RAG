"""
Automated Query Transformation / Rewriter for Corrective RAG.
When candidate chunks fail grading, the rewriter reformulates the user question
into an optimized search query targeting the underlying technical & financial facts.
"""

from dataclasses import dataclass
import json
import re
from google import genai

@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    strategy_explanation: str



class QueryRewriter:
    """Transforms unoptimized or failing queries into high-precision search queries."""
    def __init__(self, api_key: str, model_name: str="gemini-3.1-flash-lite"):
        self.client=genai.Client(api_key=api_key)
        self.model_name=model_name
        print("[QueryRewriter] Initialized.")


    def rewrite_query(self, original_query: str, failure_context: str = "") -> RewriteResult:
        """Reformulate query for semantic vector search over enterprise documents."""
        prompt = f"""You are a query optimization specialist in a Corrective RAG system.
The original user question failed to retrieve relevant documents from the NVIDIA SEC 10-K & Architecture corpus.
Original Question: {original_query}
Failure Context: {failure_context or "Initial retrieval yielded 0 relevant document chunks."}
INSTRUCTIONS:
1. Strip conversational pleasantries, pronouns, or vague phrasing.
2. Reformulate into a targeted, keyword-dense semantic query tailored for enterprise financial reports, GPU technical specifications, or SEC risk disclosures.
3. Keep the query concise (10-18 words maximum).
Respond with ONLY valid JSON:
{{
  "rewritten_query": "NVIDIA customer concentration hyperscaler cloud ASIC competition 10-K risk factors",
  "strategy": "Expanded query with formal SEC filing keywords and technical entity terms."
}}"""


        try:
            res=self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )

            raw=res.text.strip()
            cleaned = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
            data = json.loads(cleaned)

            rewritten = data.get("rewritten_query", original_query).strip()
            strategy = data.get("strategy", "Standard semantic query expansion.")


        except Exception as e:
            # Fallback heuristic: remove question words and punctuation
            clean_q = re.sub(r"[?!.,]", "", original_query)
            tokens = [w for w in clean_q.split() if w.lower() not in {"what", "who", "where", "when", "why", "how", "can", "you", "tell", "me", "about"}]
            rewritten = "NVIDIA " + " ".join(tokens)
            strategy = f"Fallback regex transformation ({e})."

        
        return RewriteResult(
            original_query=original_query,
            rewritten_query=rewritten,
            strategy_explanation=strategy
        )


    