"""
Agentic Multi-Hop RAG Pipeline.
Orchestrates the ReAct Agent, Tool Registry, and Execution Trace.
"""

from config import AgenticRAGConfig
from tools import ToolRegistry
from agent import ReActAgent, AgentExecutionResult, AgentHop


class AgenticRAGPipeline:
    """Master orchestrator for Multi-Hop Autonomous ReAct RAG."""

    def __init__(self, config: AgenticRAGConfig):
        self.config=config

        print("\n" + "=" * 60)
        print("INITIALIZING AGENTIC MULTI-HOP RAG PIPELINE")
        print("=" * 60)

        # 1. Initialize Tools
        self.tool_registry=ToolRegistry(
            db_path=config.db_path,
            data_dir=config.data_dir,
            embedding_model=config.embedding_model
        )

        # 2. Initialize Autonomous Agent
        self.agent=ReActAgent(
            api_key=config.gemini_api_key,
            tool_registry=self.tool_registry,
            model_name=config.llm_model
        )
        print("[AgenticRAGPipeline] Ready to execute multi-hop reasoning.")
        print("=" * 60)

    
    def query(self, question: str, show_details: bool=True)-> AgentExecutionResult:
        """Run the autonomous ReAct agent on a complex multi-hop question."""
        if show_details:
            print(f"\n{'─' * 60}")
            print(f"[Question] {question}")
            print(f"{'─' * 60}")

        result: AgentExecutionResult=self.agent.run(
            question=question,
            max_hops=self.config.max_agent_hops
        )

        if show_details:
            print("\n" + "═" * 60)
            print(f"AGENT REASONING TIMELINE ({result.total_hops} Hops Executed)")
            print("═" * 60)

            for hop in result.hops:
                print(f"\n📍 [Hop {hop.hop_number}]")
                print(f"🧠 Thought    : {hop.thought}")

                if hop.action_tool !="none (completed)":
                    print(f"🛠️  Action     : {hop.action_tool}[{hop.action_args}]")
                    # Truncate long observation outputs for clean terminal viewing
                    obs_preview = hop.observation[:250] + "..." if len(hop.observation) > 250 else hop.observation
                    print(f"👁️  Observation: {obs_preview}")
                else:
                    print(f"🏁 Status     : {hop.observation}")

            
            print("\n" + "═" * 60)
            print(f"FINAL SYNTHESIZED ANSWER (Tools Used: {', '.join(result.tools_used) or 'None'}):")
            print("═" * 60)
            print(result.final_answer)
            print("═" * 60 + "\n")

        return result



