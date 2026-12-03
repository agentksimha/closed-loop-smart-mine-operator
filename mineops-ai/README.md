# MineOps AI

AI-assisted closed-loop monitoring, diagnosis and supervisory control of **simulated** mining equipment.
Research prototype - disconnected from any physical machine; it does not replace OEM controllers or safety PLCs.

**AI proposes -> deterministic C++ validates -> low-level controller executes -> twin verifies -> agent reassesses.**
## Investigation state machine

<p align="center">
  <img src="dashboard/mermaid-diagram.png" width="700" alt="MineOps AI investigation state machine: monitoring, anomaly detection, diagnosis, proposal, validation, human approval, execution, response observation, verification, resolution or escalation">
</p>

Each anomaly runs this loop. Rejected or denied proposals and exhausted retries escalate to a human instead of retrying.

## 1. Build your knowledge index (do this first)

Put your documents under `data/raw_docs/<collection>/` (PDF, TXT, MD, DOCX, HTML):

    data/raw_docs/mechanical_fundamentals/   textbooks, notes
    data/raw_docs/equipment_docs/            OEM manuals, datasheets
    data/raw_docs/calculations/              formula references

Files outside those folders are assigned a collection from keywords in the filename.

    pip install -r requirements.txt
    make index                 # BAAI/bge-small-en-v1.5 embeddings (downloads the model once)
    make index-offline         # TF-IDF/SVD fallback: no download, lower quality

Output in `data/index/`:

| file | contents |
|---|---|
| `faiss.index` | dense vectors, exact cosine (FAISS IndexFlatIP) |
| `chunks.pkl` | `list[Chunk]`: text, doc title, page, collection, equipment tags, formula flag, units |
| `bm25.pkl` | `BM25Okapi` over tokenised chunks |
| `embedder.pkl` | embedder spec (model name, or fitted TF-IDF/SVD for the offline fallback) |
| `manifest.json` | build summary |

Only load `.pkl` files you built yourself (pickle can execute code on load).

**PDF parsing (two methods, automatic):** each PDF page is first parsed from its embedded text layer (`pypdf`, default).
If that yields no usable text for a page - or the text parser cannot open the file at all - that page / file is re-parsed with
OCR (Tesseract via `pytesseract` + `pdf2image`). This covers scanned and handwritten notes, including mixed PDFs.
Each chunk records `parse_method` (`text` | `ocr`) and, for OCR, `ocr_confidence`; OCR pages below 30% mean confidence are
dropped as unreadable. Handwriting accuracy with Tesseract is limited (neat block print works; cursive mostly does not).
OCR needs the Tesseract and poppler system packages (`apt install tesseract-ocr poppler-utils`); without them scanned pages are
skipped with a warning. Disable with `--no-ocr`; tune with `--ocr-dpi`, `--ocr-lang` (e.g. `eng+hin`).

```python
from ai_engine.rag.retriever import Retriever
r = Retriever.load("data/index")                       # add reranker="cross-encoder/ms-marco-MiniLM-L-6-v2" to enable rerank=True
for h in r.search("hydraulic pressure dropping, oil temperature rising", k=5,
                  collections=["equipment_docs"], equipment="hydraulic_shovel"):
    print(h.citation, h.to_dict()["score"])
```
Retrieval = BM25 + dense, Reciprocal Rank Fusion, optional cross-encoder rerank. Chunks keep a formula together with its "where ..." definitions.
`data/seed_docs/` is a tiny **test-only** corpus I wrote to exercise the pipeline; it is not OEM documentation.

## 2. Build and run

    make test        # C++ checks + Python tests
    make demo        # five fault-injection scenarios on the haul-truck twin
    python -m ai_engine.demo cooling_degradation --gemini   # real LLM (needs GEMINI_API_KEY, optionally GEMINI_MODEL)

## 3. Layout

    cpp/                      C++20: haul-truck digital twin, fault injector, low-level controller, supervisory decision engine
      src/twin_cli.cpp        JSON-lines process: twin + controller
      src/decision_cli.cpp    JSON-lines process: decision engine + append-only audit log
    ai_engine/rag/            ingestion, chunking, embedding, index build, hybrid retriever
    ai_engine/monitoring/     model-residual condition monitor
    ai_engine/agent/          contracts, read-only tools, LLM backends, agent loop
    ai_engine/feedback/       expected-vs-actual evaluator, investigation orchestrator
    ai_engine/scenarios.py    fault-injection scenarios; ai_engine/demo.py CLI

## 4. Status and limits (read before putting this on a resume)

Built and tested: RAG pipeline, haul-truck twin (thermal, lubrication, powertrain), 4 injectable faults
(cooling degradation, fan failure, lubrication degradation, coolant sensor drift), fan/load controller with rate limiting and latching
protection, deterministic decision engine with action lifecycle and audit log, response evaluator, bounded orchestrator.

Not built yet: hydraulic shovel, Isolation Forest / fault classifier (the monitor is a rule/residual stand-in),
gRPC/Protobuf, MQTT, PostgreSQL, FastAPI, Streamlit dashboard, Docker, PSO optimisation.

Limits: physics parameters are illustrative, not calibrated to any machine. All results are on synthetic data and say nothing about
real-world diagnostic accuracy. `ScriptedEngineerLLM` is a deterministic test double; the Gemini backend is written but was not run here
(no network/API key in the build environment), so LLM diagnosis quality is unmeasured. The "simulated human approver" auto-approves in demos.
