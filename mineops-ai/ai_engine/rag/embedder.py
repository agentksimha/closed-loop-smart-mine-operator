"""Embedding backends.

* SentenceTransformerEmbedder - the real backend (default `BAAI/bge-small-en-v1.5`, 384-d).
  Needs `pip install sentence-transformers` and a one-time model download.
* TfidfSvdEmbedder - offline fallback (TF-IDF -> truncated SVD / LSA). Lower quality, but it
  runs anywhere, so the pipeline and tests work without downloading a model.

Both expose: fit(texts) / encode(texts, is_query) -> float32 L2-normalised matrix.
"""
from __future__ import annotations
import pickle
from pathlib import Path
from typing import List

import numpy as np

DEFAULT_ST_MODEL = "BAAI/bge-small-en-v1.5"
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype("float32")


class SentenceTransformerEmbedder:
    kind = "sentence-transformers"

    def __init__(self, model_name: str = DEFAULT_ST_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: List[str]):  # stateless
        return self

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        if is_query and "bge" in self.model_name.lower():
            texts = [_BGE_QUERY_PREFIX + t for t in texts]
        vecs = self._load().encode(texts, batch_size=self.batch_size, show_progress_bar=len(texts) > 200,
                                   convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype("float32")

    def spec(self) -> dict:
        return {"kind": self.kind, "model_name": self.model_name, "batch_size": self.batch_size}


class TfidfSvdEmbedder:
    kind = "tfidf-svd"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: List[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")
        X = self.vectorizer.fit_transform(texts)
        dim = max(2, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=0)
        self.svd.fit(X)
        return self

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return _l2norm(self.svd.transform(X))

    def spec(self) -> dict:
        return {"kind": self.kind, "dim": self.dim}


def make_embedder(kind: str, model_name: str = DEFAULT_ST_MODEL, dim: int = 256):
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if kind == "tfidf-svd":
        return TfidfSvdEmbedder(dim)
    raise ValueError(f"unknown embedder kind {kind!r}")


def save_embedder(emb, path: Path):
    """Pickle the spec only for sentence-transformers (model is re-loaded by name);
    pickle fitted vectoriser+SVD for the TF-IDF fallback."""
    if isinstance(emb, SentenceTransformerEmbedder):
        payload = {"spec": emb.spec()}
    else:
        payload = {"spec": emb.spec(), "vectorizer": emb.vectorizer, "svd": emb.svd}
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_embedder(path: Path):
    with open(path, "rb") as f:
        payload = pickle.load(f)  # only load index files you built yourself
    spec = payload["spec"]
    if spec["kind"] == "sentence-transformers":
        return SentenceTransformerEmbedder(spec["model_name"], spec.get("batch_size", 64))
    emb = TfidfSvdEmbedder(spec["dim"])
    emb.vectorizer, emb.svd = payload["vectorizer"], payload["svd"]
    return emb
