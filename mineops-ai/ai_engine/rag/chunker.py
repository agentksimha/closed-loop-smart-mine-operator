"""Structure-preserving chunking.

Goals from the spec: keep formulas together with their variable definitions / units, keep
source + page, tag equipment applicability. We split on paragraph blocks (never mid-sentence
when avoidable) and glue a formula block to the following "where ..." definition block.
"""
import re
from typing import List, Tuple

from .config import ChunkConfig, EQUIPMENT_KEYWORDS
from .schema import Chunk

_FORMULA_RE = re.compile(
    r"(\\\[|\\\(|\$\$|\\frac|\\sum|\\int)"          # LaTeX markers
    r"|(^|\s)[A-Za-zΔσηρμτωθ_][A-Za-z0-9_{}ₐ-ₜ]*\s*=\s*[^=\n]{2,}"  # a = b*c style
)
_WHERE_RE = re.compile(r"^\s*(where|here|with|in which|nomenclature|symbols?)\b", re.I)
_UNIT_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*)?(MPa|kPa|Pa|bar|psi|kW|MW|W|kN|N·m|Nm|N|kg|t|m/s|km/h|m3/h|L/min|l/min|rpm|°C|degC|K|kJ|J|Hz|mm|cm|m|%)\b"
)


_BULLET_RE = re.compile(r"^\s*(?:[-*•▪●]|\(?\d+[\.\)]|\(?[a-z][\.\)])\s+")


def clean_ocr_text(text: str) -> str:
    """Light normalisation for OCR output: de-hyphenate line breaks, drop stray symbol-only lines,
    and re-flow lines inside a paragraph (OCR has a hard line break at every visual line)."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)                       # "hydrau-\nlic" -> "hydraulic"
    lines = [ln for ln in text.split("\n")
             if not ln.strip() or sum(c.isalnum() for c in ln) >= max(2, len(ln.strip()) // 4)]  # drop ‘|~_ ,’ noise
    out: List[str] = []
    for ln in lines:
        if not ln.strip():
            out.append("")
        elif out and out[-1] and not _BULLET_RE.match(ln) and not out[-1].endswith((".", ":", ";")):
            out[-1] += " " + ln.strip()                                     # continuation of the same paragraph
        else:
            out.append(ln.strip())
    return "\n".join(out)


def _blocks(text: str) -> List[str]:
    text = text.replace("\r\n", "\n")
    parts = re.split(r"\n\s*\n", text)
    out = []
    for p in parts:
        p = re.sub(r"[ \t]+", " ", p).strip()
        # PDFs often hard-wrap lines: join single newlines unless the line looks like a list/heading
        p = re.sub(r"(?<![\.\:\;\)])\n(?=[a-z0-9(])", " ", p)
        if p:
            out.append(p)
    return out


def has_formula(text: str) -> bool:
    return bool(_FORMULA_RE.search(text))


def detect_units(text: str, limit: int = 8) -> List[str]:
    seen = []
    for m in _UNIT_RE.finditer(text):
        u = m.group(1)
        if u not in seen:
            seen.append(u)
        if len(seen) >= limit:
            break
    return seen


def detect_equipment(text: str) -> List[str]:
    low = text.lower()
    return [eq for eq, kws in EQUIPMENT_KEYWORDS.items() if any(k in low for k in kws)]


def chunk_page(text: str, cfg: ChunkConfig, ocr: bool = False) -> List[str]:
    """Split one page into chunks. `ocr=True` applies OCR-specific cleanup before the normal block logic."""
    if ocr:
        text = clean_ocr_text(text)
    blocks = _blocks(text)
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0

    def flush():
        nonlocal cur, cur_len
        if cur:
            chunks.append("\n\n".join(cur))
        # overlap: carry last block(s) into next chunk
        cur = cur[-cfg.overlap_blocks:] if cfg.overlap_blocks and len(cur) > cfg.overlap_blocks else []
        cur_len = sum(len(b) for b in cur)

    i = 0
    while i < len(blocks):
        b = blocks[i]
        # Glue: formula block + following "where ..." definitions travel together.
        group = [b]
        j = i + 1
        if has_formula(b) or (j < len(blocks) and _WHERE_RE.match(blocks[j])):
            while j < len(blocks) and _WHERE_RE.match(blocks[j]) and sum(len(x) for x in group) < cfg.formula_hard_cap:
                group.append(blocks[j])
                j += 1
        glen = sum(len(x) for x in group)
        if cur and cur_len + glen > cfg.max_chars:
            flush()
        cur.extend(group)
        cur_len += glen
        i = j
    if cur:
        chunks.append("\n\n".join(cur))

    # merge a tiny trailing chunk into its predecessor
    if len(chunks) >= 2 and len(chunks[-1]) < cfg.min_chars:
        chunks[-2] = chunks[-2] + "\n\n" + chunks[-1]
        chunks.pop()
    # dedupe pure-overlap duplicates
    return [c for k, c in enumerate(chunks) if c.strip() and (k == 0 or c != chunks[k - 1])]
