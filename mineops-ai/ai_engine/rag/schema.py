"""Data model for an indexed chunk. Kept tiny and picklable."""
from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class Chunk:
    chunk_id: int
    text: str
    doc_title: str
    source_path: str
    page: int                      # 1-based; 1 for formats without pages
    collection: str
    equipment: List[str] = field(default_factory=list)
    has_formula: bool = False
    units: List[str] = field(default_factory=list)
    parse_method: str = "text"     # "text" (normal PDF text layer / plain formats) or "ocr" (scanned / handwritten)
    ocr_confidence: float = -1.0   # mean word confidence 0-100 for OCR chunks, -1 when not applicable

    def citation(self) -> str:
        return f"{self.doc_title}, p.{self.page}"

    def to_dict(self):
        return asdict(self)
