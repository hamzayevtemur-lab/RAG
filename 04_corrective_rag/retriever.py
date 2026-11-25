"""
Local Vector Retriever for Corrective RAG.
Embeds and retrieves candidate chunks using SentenceTransformer dense vectors.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

@dataclass
class RetrievedChunk:
    chunnk_id: str
    text: str
    source_file: str
    score: float


class CorpusRetriever:
    """Indexes narrative corpus and retrieves top-k candidate chunks."""

    def __init__(self, model_name: str="sentence-transformers/all-MiniLM-L6-v2"):
        print(f"[CorpusRetriever] Loading embedding model: {model_name}")
        self.model=SentenceTransformer(model_name)
        self.dimension=self.model.get_embedding_dimension()
        self.chunks: list[dict]=[]
        self.embeddings: np.ndarray | None=None
        print(f"[CorpusRetriever] Ready — embedding dimension: {self.dimension}")


    def index_corpus(self, data_dir: Path, chunk_size: int=600, chunk_overlap: int=80):
        """Load, chunk, and embed all .txt files from data/."""

        txt_files=sorted(data_dir.glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError(f"No .txt documents found in {data_dir}")

        all_chunks=[]
        for file_path in txt_files:
            content=file_path.read_text(encoding="utf-8")
            raw_paragraphs=content.split("\n\n")

            current=""
            for p in raw_paragraphs:
                p=p.strip()
                if not p:
                    continue
                if len(current)+len(p)<=chunk_size:
                    current=f"{current}\n\n{p}".strip()
                else:
                    if current:
                        all_chunks.append({"text": current, "source":file_path.name})
                        current=p
            
            if current:
                all_chunks.append({"text": current, "source": file_path.name})

        self.chunks=all_chunks
        texts=[c["text"] for c in all_chunks]

        print(f"[CorpusRetriever] Embedding {len(all_chunks)} chunks...")
        vectors=self.model.encode(
            texts, show_progress_bar=False,
            normalize_embeddings=True,
            batch_size=64
        )

        self.embeddings = np.array(vectors, dtype=np.float32)
        print(f"[CorpusRetriever] Successfully indexed {len(self.chunks)} chunks.")

    def retrieve(self, query: str, top_k: int=4)->list[RetrievedChunk]:
        """Dense cosine similarity retrieval."""
        if self.embeddings is None:
            raise ValueError("Corpus is not indexed. Call index_corpus() first.")

        query_vec=self.model.encode(query, normalize_embeddings=True)
        query_vec=np.array(query_vec, dtype=np.float32)

        # cosine similarity: np.dot(self.embed)
        scores=query_vec @ self.embeddings.T
        top_k=min(top_k, len(scores))

        top_indices=np.argpartition(scores, -top_k)[-top_k:]
        top_indices=top_indices[np.argsort(scores[top_indices])[::-1]]

        results=[]
        for idx in top_indices:
            score=float(scores[idx])
            data=self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunnk_id=f"chunk_{idx}",
                    text=data["text"],
                    source_file=data["source"],
                    score=score
                )
            )

        return results
