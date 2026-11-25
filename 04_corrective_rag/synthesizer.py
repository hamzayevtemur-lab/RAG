"""
Grounded Synthesizer for Corrective RAG.
Generates factually verified answers based ONLY on graded & refined evidence chunks.
If evidence is insufficient or out-of-domain, produces a structured refusal without hallucination.
"""

from dataclasses import dataclass
from google import genai
from grader import GradedDocument, DocumentGrade



@dataclass
class SynthesisOutput:
    answer: str
    evidence_used: list[GradedDocument]
    evidence_markdown: str
    is_out_of_domain: bool


class CorrectiveSynthesizer:
    """Synthesizes verified answers strictly constrained by refined evidence."""

    def __init__(self, api_key: str, model_name: str = "gemini-3.1-flash-lite"):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

        print("[CorrectiveSynthesizer] Initialized.")


    def synthesize(
        self,
        question: str,
        graded_docs: list[GradedDocument]
    ) -> SynthesisOutput:

        """Formulate answer strictly from relevant, graded facts."""

        relevant_docs = [d for d in graded_docs if d.grade == DocumentGrade.RELEVANT]

        # Case 1: Out-of-Domain or Insufficient Evidence
        if not relevant_docs:
            refusal_text = (
                "I am unable to answer this question because the provided NVIDIA SEC 10-K and technical corpus "
                "does not contain relevant facts to verify it. In Corrective RAG, out-of-domain or unverified queries "
                "are explicitly rejected to prevent hallucination."
            )
            return SynthesisOutput(
                answer=refusal_text,
                evidence_used=[],
                evidence_markdown="*Zero relevant documents found in corpus. Out-of-domain guardrail triggered.*",
                is_out_of_domain=True
            )

        # Case 2: Grounded Synthesis with Knowledge Refinement
        context_blocks = []
        evidence_md_blocks = []

        for idx, gd in enumerate(relevant_docs, 1):
            facts = gd.refined_facts if gd.refined_facts else gd.chunk.text

            context_blocks.append(
                f'<document id="{idx}" source="{gd.chunk.source_file}" confidence="{gd.confidence}">\n'
                f"{facts}\n"
                f"</document>"
            )
            evidence_md_blocks.append(
                f"### [Doc {idx}] {gd.chunk.source_file} (Confidence: {gd.confidence * 100:.1f}%)\n"
                f"- **Evaluator Assessment**: {gd.reasoning}\n"
                f"- **Refined Key Facts**:\n> {facts.replace('\n', '\n> ')}"
            )


        context_str = "\n\n".join(context_blocks)
        evidence_markdown = "\n\n---\n\n".join(evidence_md_blocks)


        prompt = f"""You are an enterprise research analyst operating in a Corrective RAG pipeline.
Answer the user's question using ONLY the refined context facts provided below.

<verified_context>
{context_str}
</verified_context>

RULES:
1. Ground every claim directly in the verified context.
2. Cite your sources using bracketed document IDs, e.g., [Doc 1], [Doc 2].
3. Do NOT extrapolate, speculate, or introduce external knowledge not present in the verified context.
4. If a specific detail is missing, explicitly state that the documents do not disclose it.

User Question: {question}
Answer:"""

        answer = ""
        for attempt in range(2):
            try:
                res = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt
                )
                answer = res.text.strip()
                break
            except Exception as e:
                if attempt == 0:
                    import time
                    time.sleep(1.0)
                    continue
                answer = f"Synthesizer encountered a network interruption ({e}). Please retry your query."

        return SynthesisOutput(
            answer=answer,
            evidence_used=relevant_docs,
            evidence_markdown=evidence_markdown,
            is_out_of_domain=False
        )