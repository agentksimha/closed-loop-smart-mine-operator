"""Two-method PDF parsing: text layer by default, OCR when the text layer is missing or the parser fails."""
import shutil
from pathlib import Path

import pytest

from ai_engine.rag.build_index import collect_chunks
from ai_engine.rag.chunker import chunk_page, clean_ocr_text
from ai_engine.rag.config import ChunkConfig, OCRConfig
from ai_engine.rag.loaders import _ocr_available, load_document, looks_empty

NEEDS_OCR = pytest.mark.skipif(_ocr_available() is not None, reason="Tesseract/pdf2image not installed")

NOTE = ["Hydraulic pump efficiency drops when internal leakage rises.",
        "Check oil temperature and working pressure before replacing the pump.",
        "Relief valve setting must be verified at 210 bar."]


def _text_pdf(path: Path, lines=NOTE):
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path))
    for i, ln in enumerate(lines):
        c.drawString(72, 750 - 20 * i, ln)
    c.save()


def _scanned_pdf(path: Path):
    """Image-only PDF (no text layer), like a scanner or phone-camera export."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=34)
    img = Image.new("RGB", (1700, 600), "white")
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(NOTE):
        d.text((60, 60 + 70 * i), ln, fill="black", font=font)
    img.save(str(path), "PDF", resolution=200)


def test_looks_empty():
    cfg = OCRConfig()
    assert looks_empty("", cfg) and looks_empty("  \n ", cfg) and looks_empty("~ | _ . , ' ` ~ | _ . , ' ` ~ | _ .", cfg)
    assert not looks_empty("A normal sentence of extracted text from a page.", cfg)


def test_clean_ocr_text_reflows_and_dehyphenates():
    raw = "The hydrau-\nlic pump wears\nout slowly.\n\n| ~\n- check filter\n- check oil"
    out = clean_ocr_text(raw)
    assert "hydraulic pump wears out slowly." in out
    assert "| ~" not in out
    assert "- check filter\n- check oil" in out  # bullets stay separate


def test_text_pdf_uses_text_parser(tmp_path):
    p = tmp_path / "typed.pdf"
    _text_pdf(p)
    pages = list(load_document(p))
    assert pages and all(pg.method == "text" for pg in pages)
    assert "Hydraulic pump" in pages[0].text


@NEEDS_OCR
def test_scanned_pdf_falls_back_to_ocr(tmp_path):
    p = tmp_path / "scan.pdf"
    _scanned_pdf(p)
    pages = list(load_document(p))
    assert len(pages) == 1 and pages[0].method == "ocr"
    assert pages[0].confidence > 50
    assert "hydraulic" in pages[0].text.lower() and "210 bar" in pages[0].text.lower()


@NEEDS_OCR
def test_text_parser_failure_falls_back_to_ocr(tmp_path, monkeypatch):
    """If pypdf cannot open the file at all, the whole document is parsed with OCR."""
    p = tmp_path / "scan.pdf"
    _scanned_pdf(p)
    import pypdf

    class Boom:
        def __init__(self, *a, **k):
            raise ValueError("simulated parser crash")
    monkeypatch.setattr(pypdf, "PdfReader", Boom)
    pages = list(load_document(p))
    assert pages and pages[0].method == "ocr"


def test_ocr_disabled_skips_scanned_pages(tmp_path):
    p = tmp_path / "scan.pdf"
    _scanned_pdf(p)
    assert list(load_document(p, OCRConfig(enabled=False))) == []


@NEEDS_OCR
def test_collect_chunks_mixes_both_methods(tmp_path):
    (tmp_path / "calculations").mkdir()
    _text_pdf(tmp_path / "calculations" / "typed.pdf", ["Bearing life L10 = (C/P)^3 in millions of revolutions.", "Where C is dynamic load rating in kN and P is equivalent load."])  # distinct text: identical chunks are de-duplicated
    _scanned_pdf(tmp_path / "calculations" / "handnotes.pdf")
    chunks = collect_chunks(tmp_path, ChunkConfig(), OCRConfig())
    methods = {c.source_path: c.parse_method for c in chunks}
    assert methods["calculations/typed.pdf"] == "text"
    assert methods["calculations/handnotes.pdf"] == "ocr"
    assert all(c.collection == "calculations" for c in chunks)
    assert all(c.ocr_confidence >= 0 for c in chunks if c.parse_method == "ocr")
