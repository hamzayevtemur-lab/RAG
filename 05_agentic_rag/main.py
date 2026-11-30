"""
Agentic Multi-Hop RAG — Main Benchmark & Interactive Runner.
Usage:
    cd 05_agentic_rag
    python main.py
"""

from config import config
from pipeline import AgenticRAGPipeline


def main():
    pipeline = AgenticRAGPipeline(config)

    benchmark_queries = [
        # 1. Multi-Hop: SQL + Calculator + Knowledge Graph
        "How much did Jensen Huang's total compensation represent as a percentage of NVIDIA's automotive revenue in FY2024, and which automotive OEM is deploying centralized DRIVE Thor computers?",
        # 2. Multi-Hop: SQL + Narrative Vector Search
        "What was the FY2024 revenue for the Data Center market, and what specific customer concentration risks does NVIDIA disclose in its SEC filing?",
        # 3. Multi-Hop: Knowledge Graph + Vector Regulatory Search
        "Which memory suppliers provide HBM3e for the H200 GPU, and what export restrictions did the US government impose in October 2023 regarding shipping chips to China?",
        # 4. Complex Math Evaluation on Financial Tables
        "What was the total revenue across all 4 specialized markets in FY2024, and what percentage of that total came from Gaming?"
    ]

    print("\n\n" + "=" * 60)
    print("RUNNING AGENTIC MULTI-HOP RAG BENCHMARK")
    print("=" * 60)

    for i, q in enumerate(benchmark_queries, 1):
        print(f"\n[Benchmark Test {i}/{len(benchmark_queries)}]")
        pipeline.query(q, show_details=True)

    # Interactive CLI loop
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE — Test any multi-hop question (type 'quit' to exit)")
    print("=" * 60)

    while True:
        user_q = input("\n> Enter multi-hop question: ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            print("Exiting Agentic RAG Explorer. Goodbye!")
            break
        if not user_q:
            continue
        pipeline.query(user_q, show_details=True)


if __name__ == "__main__":
    main()