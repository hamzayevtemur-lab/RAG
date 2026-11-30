"""
Specialized Tools Registry for Agentic RAG.
Equips the ReAct agent with:
1. SQL Database Query (Structured tabular data)
2. Vector Search (Unstructured narrative corpus)
3. Knowledge Graph Search (Multi-hop entity relationships)
4. Calculator (Exact deterministic mathematical evaluation)
"""


from dataclasses import dataclass
from pathlib import Path
import sqlite3
import re
import ast
import operator as op
from collections import defaultdict
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class ToolResult:
    tool_name: str
    input_args: str
    output_text: str
    success: bool


# ── Safe Calculator Evaluator ─────────────────────────────
OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg
}


def safe_eval_math(expr: str)->float:
    """Safely evaluate mathematical expressions without eval()."""
    def eval_node(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return OPERATORS[type(node.op)](eval_node(node.left), eval_node(node.right))
        elif isinstance(node, ast.UnaryOp):
            return OPERATORS[type(node.op)](eval_node(node.operand))
        else:
            raise TypeError(f"Unsupported math operation: {type(node)}")

    
    clean_expr = expr.replace(",", "").replace("$", "").replace("%", "").strip()
    tree = ast.parse(clean_expr, mode='eval')

    return eval_node(tree.body)


# ── Tool Registry Implementation ──────────────────────────
class ToolRegistry:
    """Central registry and executor for all Agentic RAG tools."""
    def __init__(self, db_path: Path, data_dir: Path, embedding_model: str):
        self.db_path = db_path
        self.data_dir = data_dir

        print("\n" + "=" * 60)
        print("INITIALIZING AGENTIC TOOLS REGISTRY")
        print("=" * 60)


        # 1. SQL Database Setup
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found at: {db_path}")

        self.db_conn = sqlite3.connect(db_path, check_same_thread=False)
        self.db_schema = self._fetch_sql_schema()
        print(f"[Tool: sql_database_query] Connected to: {db_path.name}")

        # 2. Vector Search Setup
        print(f"[Tool: vector_search] Loading embedding model: {embedding_model}")
        self.encoder = SentenceTransformer(embedding_model)
        self.chunks = []
        self.embeddings = None
        self._index_vector_corpus()


        # 3. Knowledge Graph Setup
        self.graph_triples = []
        self.out_edges = defaultdict(list)
        self.in_edges = defaultdict(list)
        self._populate_knowledge_graph()
        print(f"[Tool: graph_search] Initialized with {len(self.graph_triples)} verified entity relations.")
        print("=" * 60)


    # ── Tool 1: SQL Database Query ────────────────────────
    def _fetch_sql_schema(self)-> str:
        cursor = self.db_conn.cursor()
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = cursor.fetchall()

        return "\n\n".join(t[0] for t in tables if t[0])

    def sql_database_query(self, query: str)-> str:
        """Execute a read-only SQL SELECT query on nvidia_financials.db."""
        clean_sql = query.replace("```sql", "").replace("```", "").strip()

        if not clean_sql.upper().startswith("SELECT"):
            return "Error: Only read-only SELECT queries are permitted."

        try:
            cursor=self.db_conn.cursor()
            cursor.execute(clean_sql)
            rows=cursor.fetchall()

            columns = [desc[0] for desc in cursor.description] if cursor.description else []

            if not rows:
                return "Query executed successfully, but returned 0 rows."

            header = "| " + " | ".join(columns) + " |"
            sep = "| " + " | ".join(["---"] * len(columns)) + " |"
            data_rows = ["| " + " | ".join(str(val) for val in row) + " |" for row in rows]

            return "\n".join([header, sep] + data_rows)

        except Exception as e:
            return f"SQL Execution Error: {str(e)}"

    
    # ── Tool 2: Vector Search ─────────────────────────────
    def _index_vector_corpus(self, chunk_size: int=600):
        txt_files = sorted(self.data_dir.glob("*.txt"))
        all_chunks = []

        for file_path in txt_files:
            content = file_path.read_text(encoding="utf-8")

            for p in content.split("\n\n"):
                p = p.strip()
                if p:
                    all_chunks.append({"text": p, "source": file_path.name})

        self.chunks = all_chunks

        texts = [c["text"] for c in all_chunks]
        vectors = self.encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True, batch_size=64)

        self.embeddings = np.array(vectors, dtype=np.float32)
        print(f"[Tool: vector_search] Indexed {len(self.chunks)} narrative chunks.")

    
    def vector_search(self, query: str, top_k: int=3)-> str:
        """Search unstructured narrative corpus for risk factors, technical guides, and governance."""
        query_vec = self.encoder.encode(query, normalize_embeddings=True)
        query_vec = np.array(query_vec, dtype=np.float32)
        scores = query_vec @ self.embeddings.T

        top_k = min(top_k, len(scores))
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            chunk = self.chunks[idx]
            results.append(
                f"[Chunk {rank}] Source: {chunk['source']} (Relevance: {scores[idx]:.4f})\n{chunk['text']}"
            )

        return "\n\n---\n\n".join(results)

    # ── Tool 3: Knowledge Graph Search ────────────────────
    def _add_triple(self, sub: str, pred: str, obj: str, context: str = ""):
        triple = {"subject": sub, "predicate": pred, "object": obj, "context": context}
        self.graph_triples.append(triple)
        self.out_edges[sub.lower()].append(triple)
        self.in_edges[obj.lower()].append(triple)

    
    def _populate_knowledge_graph(self):
        # Hardware & Nodes
        self._add_triple("NVIDIA Hopper (H100/H200)", "FABRICATED_ON", "TSMC 4N Process Node", "Custom 4nm process")
        self._add_triple("NVIDIA Blackwell (B200)", "FABRICATED_ON", "TSMC 4NP Process Node", "Dual-die 208B transistors")
        self._add_triple("NVIDIA Grace CPU", "USES_CORE_ARCHITECTURE", "ARM Neoverse V2", "72 ARM cores per CPU")
        self._add_triple("NVIDIA Grace Hopper (GH200)", "INTERCONNECT", "NVLink-C2C", "900 GB/s coherent bandwidth")

        # Packaging & Bottlenecks
        self._add_triple("NVIDIA Hopper (H100/H200)", "PACKAGED_WITH", "TSMC CoWoS", "Chip-on-Wafer-on-Substrate packaging")
        self._add_triple("NVIDIA Blackwell (B200)", "PACKAGED_WITH", "TSMC CoWoS", "Dual-reticle multi-die packaging")
        self._add_triple("TSMC CoWoS", "OUTSTANDING_CAPACITY_COMMITMENT", "$16.05 Billion", "Multi-year capacity reservation guarantee")
        self._add_triple("TSMC CoWoS", "PRIMARY_BOTTLENECK_FACTOR", "Advanced Packaging Capacity", "Revenue constrained by packaging availability")

        # Memory Supply Chain
        self._add_triple("NVIDIA H100 SXM5", "MEMORY_CONFIG", "80GB HBM3 (3,350 GB/s)", "5 active stacks")
        self._add_triple("NVIDIA H200 SXM5", "MEMORY_CONFIG", "141GB HBM3e (4,800 GB/s)", "6 active stacks")
        self._add_triple("NVIDIA B200", "MEMORY_CONFIG", "192GB HBM3e (8,000 GB/s)", "8 active stacks")
        self._add_triple("141GB HBM3e", "PRIMARY_SUPPLIER", "SK Hynix", "Mass producing 8-high HBM3e at 1.2 TB/s")
        self._add_triple("141GB HBM3e", "SECONDARY_SUPPLIERS", "Samsung Electronics & Micron Technology", "Qualification ramp")

        # Regulation & OEM Partnerships
        self._add_triple("NVIDIA Data Center", "REGULATED_BY", "USG Export Control Rules (Oct 2023)", "Restricts high-compute accelerators")
        self._add_triple("USG Export Control Rules (Oct 2023)", "RESTRICTED_CHIPS", "A100, A800, H100, H800, L40, L40S, RTX 4090", "Exceeds density thresholds")
        self._add_triple("NVIDIA China Compliant Chip", "COMPLIANT_PRODUCT", "H20 GPU", "Modified density compliant with BIS")
        self._add_triple("NVIDIA DRIVE Platform", "AUTOMOTIVE_OEM_PARTNER", "Mercedes-Benz", "Next-gen S-Class and EQS architecture")
        self._add_triple("NVIDIA DRIVE Thor", "AUTOMOTIVE_OEM_PARTNER", "BYD", "World's largest EV maker deploying centralized compute")

    
    def graph_search(self, entity: str, max_hops: int = 2) -> str:
        """Traverse multi-hop relationships for hardware, packaging, suppliers, and automotive partners."""
        entity_lower = entity.lower().strip()
        matched = set()

        all_nodes = set(self.out_edges.keys()) | set(self.in_edges.keys())
        for node in all_nodes:
            if entity_lower in node or any(w in node for w in entity_lower.split() if len(w) > 3):
                matched.add(node)
        if not matched:
            return f"No graph relationships found matching entity: '{entity}'."

        visited_triples = []
        seen = set()
        frontier = set(matched)

        for _ in range(max_hops):
            next_frontier = set()

            for ent in frontier:
                for t in self.out_edges.get(ent, []):
                    key = (t["subject"], t["predicate"], t["object"])
                    if key not in seen:
                        seen.add(key)
                        visited_triples.append(t)
                        next_frontier.add(t["object"].lower())

                for t in self.in_edges.get(ent, []):
                    key = (t["subject"], t["predicate"], t["object"])
                    if key not in seen:
                        seen.add(key)
                        visited_triples.append(t)
                        next_frontier.add(t["subject"].lower())

            frontier = next_frontier

        lines = [f"- **{t['subject']}** ──`[{t['predicate']}]`──► **{t['object']}**" + (f" *({t['context']})*" if t['context'] else "") for t in visited_triples]
        return "\n".join(lines) if lines else "No multi-hop connections discovered."

    # ── Tool 4: Calculator ────────────────────────────────
    def calculator(self, expression: str) -> str:
        """Perform exact mathematical arithmetic (percentages, growth rates, sums, divisions)."""
        try:
            val = safe_eval_math(expression)
            return f"{expression} = {val:,.4f}".rstrip('0').rstrip('.')
        except Exception as e:
            return f"Math Evaluation Error for '{expression}': {str(e)}"

    # ── Dispatcher ────────────────────────────────────────
    def execute_tool(self, tool_name: str, args: str) -> ToolResult:
        """Dispatch tool by name and return structured result."""

        args_clean = args.strip().strip("'\"")
        name = tool_name.strip().lower()

        if name == "sql_database_query":
            output = self.sql_database_query(args_clean)
        elif name == "vector_search":
            output = self.vector_search(args_clean)
        elif name == "graph_search":
            output = self.graph_search(args_clean)
        elif name == "calculator":
            output = self.calculator(args_clean)
        else:
            output = f"Unknown tool: '{tool_name}'. Available tools: sql_database_query, vector_search, graph_search, calculator."
            return ToolResult(tool_name=tool_name, input_args=args, output_text=output, success=False)
            
        return ToolResult(
            tool_name=tool_name,
            input_args=args,
            output_text=output,
            success=not output.startswith("Error") and not output.startswith("SQL Execution Error")
        )







