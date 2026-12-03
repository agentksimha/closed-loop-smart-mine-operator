"""Shared RAG configuration and the artifact filenames that `build_index.py` writes."""
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = REPO_ROOT / "data" / "raw_docs"
DEFAULT_INDEX_DIR = REPO_ROOT / "data" / "index"

# Artifact filenames inside the index directory
FAISS_FILE = "faiss.index"        # dense vectors (FAISS IndexFlatIP, L2-normalised -> cosine)
CHUNKS_FILE = "chunks.pkl"        # list[Chunk] with text + metadata
BM25_FILE = "bm25.pkl"            # rank_bm25.BM25Okapi over tokenised chunk text
EMBEDDER_FILE = "embedder.pkl"    # embedder spec (+ fitted state for the TF-IDF fallback)
MANIFEST_FILE = "manifest.json"   # human-readable build info

# Knowledge collections (subfolder name under data/raw_docs = collection).
COLLECTIONS = (
    "mechanical_fundamentals",
    "equipment_docs",
    "calculations",
)

# Keyword -> collection fallback when a file is not inside a collection subfolder.
COLLECTION_KEYWORDS = {
    "calculations": ("formula", "calculation", "equations", "handbook"),
    "equipment_docs": ("manual", "operator", "parts", "oem", "datasheet", "spec"),
}
DEFAULT_COLLECTION = "mechanical_fundamentals"

# Equipment applicability tags detected from chunk text.
EQUIPMENT_KEYWORDS = {
    "haul_truck": ("haul truck", "dump truck", "dumper", "rigid-frame", "rigid frame", "off-highway truck"),
    "hydraulic_shovel": ("hydraulic shovel", "hydraulic excavator", "face shovel", "backhoe"),
    "excavator": ("excavator",),
    "lhd": ("lhd", "load-haul-dump", "load haul dump", "scooptram"),
    "conveyor": ("conveyor", "belt conveyor", "idler", "pulley"),
}


@dataclass
class OCRConfig:
    """Fallback parser for scanned / handwritten pages (used only when normal text extraction fails)."""
    min_chars: int = 25          # a page with fewer extracted chars than this is treated as "no text layer"
    min_alpha_ratio: float = 0.5 # ...as is a page whose text is mostly garbage (letters / non-space chars)
    dpi: int = 300               # rasterisation resolution; 300 is the usual OCR sweet spot
    lang: str = "eng"
    psm: int = 6                 # tesseract page-segmentation mode: 6 = single uniform block (good for notes)
    min_confidence: float = 30.0 # OCR pages with mean word confidence below this are dropped as unreadable
    enabled: bool = True


@dataclass
class ChunkConfig:
    max_chars: int = 1100        # soft target chunk size
    min_chars: int = 200         # merge tiny trailing chunks into the previous one
    overlap_blocks: int = 1      # paragraph blocks repeated at start of next chunk
    formula_hard_cap: int = 1800 # a formula + its "where ..." definitions may exceed max_chars up to this
