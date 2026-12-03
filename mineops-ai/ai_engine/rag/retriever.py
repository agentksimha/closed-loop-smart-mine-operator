"""Hybrid retriever: BM25 + dense (FAISS) -> Reciprocal Rank Fusion -> optional cross-encoder rerank.

    r = Retriever.load("data/index")
    hits = r.search("hydraulic oil temperature rising pump efficiency", k=5,
                    collections=["equipment_docs"], equipment="hydraulic_shovel")
    for h in hits: print(h.citation, h.score, h.text[:120])
"""
from __future__ import annotations
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import faiss
import numpy as np

from .build_index import tokenize
from .config import BM25_FILE, CHUNKS_FILE, DEFAULT_INDEX_DIR, EMBEDDER_FILE, FAISS_FILE, MANIFEST_FILE
from .embedder import load_embedder
from .schema import Chunk

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def citation(self) -> str:
        return self.chunk.citation()

    def to_dict(self) -> dict:
        c = self.chunk
        return {"chunk_id": c.chunk_id, "citation": c.citation(), "collection": c.collection,
                "equipment": c.equipment, "has_formula": c.has_formula, "units": c.units,
                "parse_method": c.parse_method,
                "score": round(float(self.score), 4), "text": c.text}


class Retriever:
    def __init__(self, index, chunks: List[Chunk], bm25, embedder, reranker_name: Optional[str] = None):
        self.index, self.chunks, self.bm25, self.embedder = index, chunks, bm25, embedder
        self._reranker_name = reranker_name
        self._reranker = None

    @classmethod
    def load(cls, index_dir: Path | str = DEFAULT_INDEX_DIR, reranker: Optional[str] = None) -> "Retriever":
        d = Path(index_dir)
        missing = [f for f in (FAISS_FILE, CHUNKS_FILE, BM25_FILE, EMBEDDER_FILE) if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"Index incomplete in {d}: missing {missing}. Run ai_engine.rag.build_index first.")
        index = faiss.read_index(str(d / FAISS_FILE))
        with open(d / CHUNKS_FILE, "rb") as f:
            chunks = pickle.load(f)  # trusted, self-built artifact
        with open(d / BM25_FILE, "rb") as f:
            bm25 = pickle.load(f)
        embedder = load_embedder(d / EMBEDDER_FILE)
        if index.ntotal != len(chunks):
            raise ValueError("faiss.index and chunks.pkl are out of sync - rebuild the index")
        return cls(index, chunks, bm25, embedder, reranker)

    # ------------------------------------------------------------------ search
    def _allowed(self, collections: Optional[Sequence[str]], equipment: Optional[str]):
        colls = set(collections) if collections else None

        def ok(c: Chunk) -> bool:
            if colls and c.collection not in colls:
                return False
            # generic chunks (no equipment tag) stay eligible: fundamentals apply to everything
            if equipment and c.equipment and equipment not in c.equipment:
                return False
            return True
        return ok

    def search(self, query: str, k: int = 5, collections: Optional[Iterable[str]] = None,
               equipment: Optional[str] = None, candidates: int = 40, rerank: bool = False,
               rrf_k: int = 60, w_dense: float = 1.0, w_bm25: float = 1.0) -> List[Hit]:
        if not query.strip():
            return []
        ok = self._allowed(list(collections) if collections else None, equipment)
        n = len(self.chunks)
        cand = min(candidates, n)

        qv = self.embedder.encode([query], is_query=True)
        _, ids = self.index.search(qv, cand)
        dense_order = [int(i) for i in ids[0] if i >= 0 and ok(self.chunks[int(i)])]

        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:cand]
        bm25_order = [int(i) for i in top if scores[i] > 0 and ok(self.chunks[int(i)])]

        fused = {}
        dr = {cid: r for r, cid in enumerate(dense_order, 1)}
        br = {cid: r for r, cid in enumerate(bm25_order, 1)}
        for cid, r in dr.items():
            fused[cid] = fused.get(cid, 0.0) + w_dense / (rrf_k + r)
        for cid, r in br.items():
            fused[cid] = fused.get(cid, 0.0) + w_bm25 / (rrf_k + r)

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        hits = [Hit(self.chunks[cid], s, dr.get(cid), br.get(cid)) for cid, s in ranked[: max(k, 20 if rerank else k)]]

        if rerank and hits:
            hits = self._rerank(query, hits)
        return hits[:k]

    def _rerank(self, query: str, hits: List[Hit]) -> List[Hit]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self._reranker_name or DEFAULT_RERANKER)
        s = self._reranker.predict([(query, h.text) for h in hits])
        for h, sc in zip(hits, s):
            h.score = float(sc)
        return sorted(hits, key=lambda h: -h.score)

    def manifest(self) -> dict:
        return {"n_chunks": len(self.chunks), "embedder": self.embedder.spec()}
