import shutil
from pathlib import Path

import pytest

from ai_engine.rag.build_index import build
from ai_engine.rag.chunker import chunk_page, has_formula
from ai_engine.rag.config import ChunkConfig
from ai_engine.rag.retriever import Retriever

SEED = Path(__file__).resolve().parents[2] / "data" / "seed_docs"


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    out = tmp_path_factory.mktemp("idx")
    build(SEED, out, "tfidf-svd", "", ChunkConfig())
    return Retriever.load(out)


def test_formula_kept_with_where_block():
    text = "Intro paragraph about pumps.\n\nP_h = dp * Q\n\nwhere P_h is power in W and dp is pressure in Pa."
    chunks = chunk_page(text, ChunkConfig(max_chars=40))
    joined = [c for c in chunks if "P_h = dp * Q" in c]
    assert joined and "where P_h is power" in joined[0]
    assert has_formula(text)


def test_artifacts_written_and_in_sync(retriever):
    assert retriever.index.ntotal == len(retriever.chunks) > 0


def test_hydraulic_leakage_query(retriever):
    hits = retriever.search("hydraulic pressure dropping while oil temperature rising", k=3)
    assert any("hydraulic" in h.citation.lower() for h in hits[:2])


def test_cooling_query_finds_cooling_doc(retriever):
    hits = retriever.search("coolant temperature rising under load radiator", k=3)
    assert any("cool" in h.citation.lower() or "thermal" in h.citation.lower() for h in hits[:2])


def test_collection_filter(retriever):
    hits = retriever.search("hydraulic power formula", k=5, collections=["calculations"])
    assert hits and all(h.chunk.collection == "calculations" for h in hits)


def test_equipment_filter_keeps_generic_chunks(retriever):
    hits = retriever.search("oil temperature", k=5, equipment="haul_truck")
    assert all((not h.chunk.equipment) or "haul_truck" in h.chunk.equipment for h in hits)


def test_empty_query(retriever):
    assert retriever.search("   ") == []


def test_missing_index_message(tmp_path):
    with pytest.raises(FileNotFoundError):
        Retriever.load(tmp_path)
