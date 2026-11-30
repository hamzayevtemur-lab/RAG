"""
Autonomous ReAct (Reasoning + Acting) Agent for Multi-Hop RAG.
Interleaves internal thoughts, dynamic tool selection, and scratchpad memory
to answer complex multi-source enterprise questions.
"""

from dataclasses import dataclass, field
import re
from google import genai
from tools import ToolRegistry, ToolResult


@dataclass
class AgentHop:
    hop_number: int
    thought: str
    action_tool: str
    action_args: str
    observation: str


@dataclass
class AgentExecutionResult:
    question: str
    hops: list[AgentHop]
    final_answer: str
    total_hops: int
    tools_used: list[str]


class ReActAgent:
    """Multi-hop autonomous agent with scratchpad memory and tool execution."""

    def __init__(self, api_key: str, tool_registry: ToolRegistry, model_name: str= "gemini-3.1-flash-lite"):
        self.client = genai.Client(api_key=api_key)
        self.tools = tool_registry
        self.model_name = model_name
        print("[ReActAgent] Autonomous reasoning core initialized.")


    def run(self, question: str, max_hops: int=5)-> AgentExecutionResult:
        """Execute the multi-hop Reasoning + Acting loop until Final Answer."""
        hops: list[AgentHop]=[]
        tools_used: set[str]=set()

        scratchpad = ""


        system_instruction = f"""You are an elite enterprise financial and hardware research agent.
        You solve complex multi-hop questions about NVIDIA by reasoning step-by-step and using tools.

    AVAILABLE TOOLS:
    1. sql_database_query[SELECT ...]:
        - Run read-only SQLite SELECT queries on SEC tables.
        - Tables available:
        {self.tools.db_schema}

    2. vector_search[search keywords]:
        - Search narrative SEC filings, earnings calls, risk factors, and software architecture.

    3. graph_search[entity name]:
        - Discover multi-hop supply chain connections, memory suppliers, foundries, TSMC packaging bottlenecks, or automotive OEM partners.

    4. calculator[arithmetic expression]:
        - Deterministic arithmetic. Example: calculator[(34214000 / 1091000000) * 100]

    FORMAT RULES:
    At each turn, you MUST use one of the two formats:

    Option A (Take an Action):
    Thought: <what you are thinking and what information you still need>
    Action: <tool_name>[<tool_arguments>]

    Option B (Final Answer - when you have sufficient information):
    Thought: <I have all the facts required to comprehensively answer the question>
    Final Answer: <your full, detailed, grounded final answer citing the data discovered>

    IMPORTANT RULES:
    - Never guess numerical data or math. Use `sql_database_query` and `calculator`.
    - Do not repeat an action if you already have the observation in your scratchpad.
    - Keep your thoughts focused and direct.
"""

        for hop_idx in range(1, max_hops+1):
            prompt = f"""{system_instruction}

            User Question: {question}

            Current Scratchpad Memory:
            {scratchpad if scratchpad else "(No actions taken yet)"}

            Next Step:"""

            text = ""
            for attempt in range(2):
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt
                    )
                    text = response.text.strip()
                    break
                except Exception as e:
                    if attempt == 0:
                        import time
                        time.sleep(1.0)
                        continue
                    text = f"Thought: Error reaching model API ({e}). Final Answer: Unable to complete due to API interruption."

            # Check if Agent reached Final Answer
            if "Final Answer:" in text:
                final_answer_part = text.split("Final Answer:", 1)[1].strip()
                thought_part = text.split("Final Answer:", 1)[0].replace("Thought:", "").strip()

                hops.append(
                    AgentHop(
                        hop_number=hop_idx,
                        thought=thought_part or "Sufficient evidence collected.",
                        action_tool="none (completed)",
                        action_args="",
                        observation="Goal accomplished. Emitted Final Answer."
                    )
                )

                return AgentExecutionResult(
                    question=question,
                    hops=hops,
                    final_answer=final_answer_part,
                    total_hops=len(hops),
                    tools_used=list(tools_used)
                )

            # Parse Thought and Action
            thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
            action_match = re.search(r"Action:\s*(\w+)\[(.*?)\]", text, re.DOTALL)

            thought = thought_match.group(1).strip() if thought_match else "Analyzing next hop..."

            if not action_match:
                # If agent failed to format Action properly, prompt continuation or fallback
                scratchpad += f"\nThought: {thought}\nObservation: Please use the strict format 'Action: tool_name[arguments]'.\n"
                continue

            tool_name = action_match.group(1).strip()
            tool_args = action_match.group(2).strip()

            # Execute Tool
            tool_res: ToolResult = self.tools.execute_tool(tool_name, tool_args)
            tools_used.add(tool_name)


            hops.append(AgentHop(
                hop_number=hop_idx,
                thought=thought,
                action_tool=tool_name,
                action_args=tool_args,
                observation=tool_res.output_text
            ))

            # Update scratchpad for next iteration
            scratchpad += f"\nThought: {thought}\nAction: {tool_name}[{tool_args}]\nObservation:\n{tool_res.output_text}\n"

        # If loop reached max_hops without emitting Final Answer, force synthesis
        force_prompt = f"""Synthesize a complete final answer based strictly on the scratchpad observations below.
                        Question: {question}

                        Scratchpad: {scratchpad}

                        Final Answer:"""

        res = self.client.models.generate_content(model=self.model_name, contents=force_prompt)

        return AgentExecutionResult(
            question=question,
            hops=hops,
            final_answer=res.text.strip(),
            total_hops=len(hops),
            tools_used=list(tools_used)
        )





