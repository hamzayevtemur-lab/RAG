"""
Corrective RAG (CRAG) & Self-RAG — Main Benchmark & Interactive Runner.
Usage:
    cd 04_corrective_rag
    python main.py
"""

from config import config
from pipeline import CorrectiveRAGPipeline


def main():
    pipeline = CorrectiveRAGPipeline(config)
    pipeline.index()

    benchmark_queries = [
        # 1. Clean factual query (High Confidence -> Direct Grounded Synthesis)
        "What are the technical memory specifications of the NVIDIA H200 SXM5, and how much bandwidth does it deliver?",
        # 2. Complex Risk Factors Query (Tests Knowledge Refinement: extracting risk statements from dense SEC text)
        "What specific business risks does NVIDIA face regarding customer concentration and hyperscaler internal ASICs?",
        # 3. Colloquial / Vague Query (Triggers Query Rewriter reformulation)
        "Tell me about the big chip packaging squeeze and what they paid TSMC to fix it.",
        # 4. Out-of-Domain Query (Tests Hallucination Auditor & Clean Refusal Guardrail)
        "What was the total unit sales and revenue for Apple Vision Pro in Q1 2024?"
    ]

    print("\n\n" + "=" * 60)
    print("RUNNING CORRECTIVE RAG BENCHMARK (CRAG & SELF-RAG AUDIT)")
    print("=" * 60)

    for i, q in enumerate(benchmark_queries, 1):
        print(f"\n[Benchmark Test {i}/{len(benchmark_queries)}]")
        pipeline.query(q, show_details=True)

    # Interactive CLI loop
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE — Test any question (type 'quit' to exit)")
    print("=" * 60)

    while True:
        user_q = input("\n> Enter question: ").strip()

        if user_q.lower() in ("quit", "exit", "q"):
            print("Exiting Corrective RAG Explorer. Goodbye!")
            break

        if not user_q:
            continue
        
        pipeline.query(user_q, show_details=True)


if __name__ == "__main__":
    main()