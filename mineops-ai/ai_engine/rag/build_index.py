"""Build the MineOps knowledge index.

    python -m ai_engine.rag.build_index --docs data/raw_docs --out data/index
    python -m ai_engine.rag.build_index --docs data/raw_docs --embedder tfidf-svd   # offline fallback

Layout of --docs (subfolder name = collection; anything else is guessed from the filename):
    data/raw_docs/mechanical_fundamentals/*.pdf
    data/raw_docs/equipment_docs/*.pdf
    data/raw_docs/calculations/*.pdf

PDF parsing: the embedded text layer is used by default; any page (or whole file) where that fails is
re-parsed with OCR (Tesseract) so scanned / handwritten notes are chunked too. Use --no-ocr to disable.

Writes into --out:  faiss.index  chunks.pkl  bm25.pkl  embedder.pkl  manifest.json
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import List

import faiss
from rank_bm25 import BM25Okapi

from .chunker import chunk_page, detect_equipment, detect_units, has_formula
from .config import (BM25_FILE, CHUNKS_FILE, COLLECTION_KEYWORDS, COLLECTIONS, ChunkConfig, OCRConfig,
                     DEFAULT_COLLECTION, DEFAULT_DOCS_DIR, DEFAULT_INDEX_DIR, EMBEDDER_FILE,
                     FAISS_FILE, MANIFEST_FILE)
from .embedder import DEFAULT_ST_MODEL, make_embedder, save_embedder
from .loaders import SUPPORTED, load_document
from .schema import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def infer_collection(path: Path, root: Path) -> str:
    rel = path.relative_to(root).parts
    if len(rel) > 1 and rel[0] in COLLECTIONS:
        return rel[0]
    name = path.stem.lower()
    for coll, kws in COLLECTION_KEYWORDS.items():
        if any(k in name for k in kws):
            return coll
    return DEFAULT_COLLECTION


def pretty_title(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip()


def collect_chunks(docs_dir: Path, cfg: ChunkConfig, ocr_cfg: OCRConfig | None = None) -> List[Chunk]:
    ocr_cfg = ocr_cfg or OCRConfig()
    files = sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
                   and not p.name.lower().startswith("readme"))
    if not files:
        raise SystemExit(f"No supported documents found under {docs_dir} ({', '.join(sorted(SUPPORTED))})")
    chunks: List[Chunk] = []
    seen_hashes = set()
    for path in files:
        coll = infer_collection(path, docs_dir)
        title = pretty_title(path)
        n_before = len(chunks)
        try:
            for pg in load_document(path, ocr_cfg):
                page_no = pg.number
                is_ocr = pg.method == "ocr"
                for text in chunk_page(pg.text, cfg, ocr=is_ocr):
                    h = hashlib.md5(text.encode("utf-8")).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    chunks.append(Chunk(chunk_id=len(chunks), text=text, doc_title=title,
                                        source_path=str(path.relative_to(docs_dir)), page=page_no,
                                        collection=coll, equipment=detect_equipment(text),
                                        has_formula=has_formula(text), units=detect_units(text),
                                        parse_method=pg.method, ocr_confidence=pg.confidence))
        except Exception as e:
            print(f"  ! skipped {path.name}: {e}", file=sys.stderr)
            continue
        new = chunks[n_before:]
        n_ocr = sum(c.parse_method == "ocr" for c in new)
        note = f", {n_ocr} via OCR" if n_ocr else ""
        print(f"  {path.relative_to(docs_dir)} -> {len(new)} chunks [{coll}]{note}")
    return chunks


def build(docs_dir: Path, out_dir: Path, embedder_kind: str, model_name: str, cfg: ChunkConfig,
          ocr_cfg: OCRConfig | None = None) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading documents from {docs_dir}")
    chunks = collect_chunks(docs_dir, cfg, ocr_cfg)
    if not chunks:
        raise SystemExit("Documents were found but no text could be extracted (for scanned PDFs install Tesseract + poppler so the OCR fallback can run).")
    texts = [c.text for c in chunks]

    print(f"Embedding {len(texts)} chunks with {embedder_kind}")
    emb = make_embedder(embedder_kind, model_name).fit(texts)
    vecs = emb.encode(texts, is_query=False)
    index = faiss.IndexFlatIP(vecs.shape[1])  # exact cosine search; fine up to ~100k chunks
    index.add(vecs)

    bm25 = BM25Okapi([tokenize(t) for t in texts])

    faiss.write_index(index, str(out_dir / FAISS_FILE))
    with open(out_dir / CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)
    with open(out_dir / BM25_FILE, "wb") as f:
        pickle.dump(bm25, f)
    save_embedder(emb, out_dir / EMBEDDER_FILE)

    per_coll = {}
    for c in chunks:
        per_coll[c.collection] = per_coll.get(c.collection, 0) + 1
    manifest = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "docs_dir": str(docs_dir),
        "n_documents": len({c.source_path for c in chunks}),
        "n_chunks": len(chunks),
        "chunks_per_collection": per_coll,
        "formula_chunks": sum(c.has_formula for c in chunks),
        "chunks_per_parse_method": {m: sum(c.parse_method == m for c in chunks) for m in ("text", "ocr")},
        "ocr_enabled": (ocr_cfg or OCRConfig()).enabled,
        "embedder": emb.spec(),
        "embedding_dim": int(vecs.shape[1]),
        "chunk_config": cfg.__dict__,
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    ap.add_argument("--embedder", choices=["sentence-transformers", "tfidf-svd"], default="sentence-transformers")
    ap.add_argument("--model", default=DEFAULT_ST_MODEL, help="sentence-transformers model name")
    ap.add_argument("--max-chars", type=int, default=ChunkConfig.max_chars)
    ap.add_argument("--no-ocr", action="store_true", help="disable the scanned-PDF OCR fallback")
    ap.add_argument("--ocr-dpi", type=int, default=OCRConfig.dpi)
    ap.add_argument("--ocr-lang", default=OCRConfig.lang, help="tesseract language code(s), e.g. eng or eng+hin")
    args = ap.parse_args(argv)
    cfg = ChunkConfig(max_chars=args.max_chars)
    ocr_cfg = OCRConfig(enabled=not args.no_ocr, dpi=args.ocr_dpi, lang=args.ocr_lang)
    build(args.docs, args.out, args.embedder, args.model, cfg, ocr_cfg)


if __name__ == "__main__":
    main()
