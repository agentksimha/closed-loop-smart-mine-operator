"""Document loaders. Each yields `Page(number, text, method, confidence)` so citations keep page numbers
and downstream code knows how the text was obtained.

PDF parsing uses two methods, in order:
  1. "text" - pypdf extraction of the embedded text layer (default; fast, exact).
  2. "ocr"  - rasterise the page and run Tesseract (scanned documents, photographed or handwritten notes).

The OCR fallback is applied **per page**, so a text PDF with a few scanned pages is handled correctly, and
for the whole file when the text parser fails outright (corrupt/odd PDFs that pypdf cannot open).
Handwriting accuracy with Tesseract is limited: low-confidence pages are dropped rather than indexed as noise.
"""
from __future__ import annotations
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from .config import OCRConfig

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".docx", ".html", ".htm"}


@dataclass
class Page:
    number: int                 # 1-based
    text: str
    method: str = "text"        # "text" | "ocr"
    confidence: float = -1.0    # OCR mean word confidence (0-100); -1 when not OCR


# ------------------------------------------------------------------ quality check
def looks_empty(text: str, cfg: OCRConfig) -> bool:
    """True when extracted text is missing or garbage, i.e. the page probably has no usable text layer."""
    stripped = re.sub(r"\s+", "", text or "")
    if len(stripped) < cfg.min_chars:
        return True
    alpha = sum(ch.isalnum() for ch in stripped)
    return (alpha / len(stripped)) < cfg.min_alpha_ratio


# ------------------------------------------------------------------ OCR (scanned / handwritten)
def _ocr_available() -> Optional[str]:
    """Return None if OCR can run, else a human-readable reason it cannot."""
    try:
        import pytesseract
        import pdf2image  # noqa: F401
        pytesseract.get_tesseract_version()
    except ImportError as e:
        return f"missing Python package ({e.name}); pip install pytesseract pdf2image"
    except Exception:
        return "Tesseract binary not found; install it (apt install tesseract-ocr / brew install tesseract) and poppler"
    return None


def _ocr_page(path: Path, page_no: int, cfg: OCRConfig) -> Page:
    """OCR one page (only that page is rasterised, so memory stays flat on large books)."""
    import pytesseract
    from pdf2image import convert_from_path
    from PIL import ImageOps

    imgs = convert_from_path(str(path), dpi=cfg.dpi, first_page=page_no, last_page=page_no, grayscale=True)
    if not imgs:
        return Page(page_no, "", "ocr", 0.0)
    img = ImageOps.autocontrast(imgs[0])  # helps faint pencil / low-contrast scans
    config = f"--psm {cfg.psm}"
    data = pytesseract.image_to_data(img, lang=cfg.lang, config=config, output_type=pytesseract.Output.DICT)
    # rebuild text line-by-line (tesseract gives block/par/line ids) and collect word confidences
    lines: dict = {}
    confs = []
    for txt, conf, blk, par, ln in zip(data["text"], data["conf"], data["block_num"],
                                       data["par_num"], data["line_num"]):
        txt = (txt or "").strip()
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = -1.0
        if not txt or conf < 0:
            continue
        lines.setdefault((blk, par, ln), []).append(txt)
        confs.append(conf)
    # blank line between paragraphs so the chunker sees paragraph blocks
    out, last_par = [], None
    for (blk, par, ln), words in lines.items():
        if last_par is not None and (blk, par) != last_par:
            out.append("")
        out.append(" ".join(words))
        last_par = (blk, par)
    text = "\n".join(out)
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return Page(page_no, text, "ocr", round(mean_conf, 1))


# ------------------------------------------------------------------ PDF: text first, OCR fallback
def _load_pdf(path: Path, ocr: OCRConfig) -> Iterator[Page]:
    ocr_problem = _ocr_available() if ocr.enabled else "OCR disabled"
    warned = False

    def fallback(page_no: int, reason: str) -> Optional[Page]:
        nonlocal warned
        if ocr_problem:
            if not warned:
                print(f"  ! {path.name}: {reason}, OCR unavailable ({ocr_problem})", file=sys.stderr)
                warned = True
            return None
        try:
            pg = _ocr_page(path, page_no, ocr)
        except Exception as e:  # rasterise/OCR failure on one page must not abort the book
            print(f"  ! {path.name} p.{page_no}: OCR failed ({e})", file=sys.stderr)
            return None
        if pg.confidence < ocr.min_confidence or looks_empty(pg.text, ocr):
            return None  # unreadable (blank page, illustration, illegible handwriting)
        return pg

    # --- method 1: text layer
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            reader.decrypt("")  # many "protected" PDFs only restrict printing/copying
        n_pages = len(reader.pages)
    except Exception as e:
        # the text parser cannot open the file at all -> whole document goes to method 2
        print(f"  ~ {path.name}: text parser failed ({e}); using OCR for the whole file", file=sys.stderr)
        try:
            from pdf2image import pdfinfo_from_path
            n_pages = int(pdfinfo_from_path(str(path))["Pages"])
        except Exception as e2:
            raise RuntimeError(f"neither text parser nor OCR could open the PDF: {e2}") from e2
        for i in range(1, n_pages + 1):
            pg = fallback(i, "text parser failed")
            if pg:
                yield pg
        return

    for i in range(1, n_pages + 1):
        try:
            text = reader.pages[i - 1].extract_text() or ""
        except Exception:  # corrupt page
            text = ""
        if not looks_empty(text, ocr):
            yield Page(i, text, "text")
            continue
        pg = fallback(i, "no usable text layer")  # method 2: scanned / handwritten page
        if pg:
            yield pg
        elif text.strip():
            yield Page(i, text, "text")  # keep whatever little the text layer gave us


# ------------------------------------------------------------------ other formats (always "text")
def _load_text(path: Path) -> Iterator[Page]:
    yield Page(1, path.read_text(encoding="utf-8", errors="ignore"))


def _load_docx(path: Path) -> Iterator[Page]:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise RuntimeError("pip install python-docx to ingest .docx files") from e
    d = docx.Document(str(path))
    yield Page(1, "\n\n".join(p.text for p in d.paragraphs if p.text.strip()))


def _load_html(path: Path) -> Iterator[Page]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)</(p|div|h\d|li|tr|br)\s*>", "\n\n", raw)
    text = re.sub(r"<[^>]+>", " ", raw)
    yield Page(1, re.sub(r"[ \t]+", " ", text))


def load_document(path: Path, ocr: Optional[OCRConfig] = None) -> Iterator[Page]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path, ocr or OCRConfig())
    if ext in {".txt", ".md", ".markdown"}:
        return _load_text(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext in {".html", ".htm"}:
        return _load_html(path)
    raise ValueError(f"Unsupported file type: {path}")
