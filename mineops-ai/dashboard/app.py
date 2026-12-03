"""MineOps AI dashboard (Streamlit).

    streamlit run dashboard/app.py

Tabs: knowledge search (RAG) | closed-loop simulation | pipeline self-test | index overview.
The simulation is synthetic; nothing here connects to a physical machine.
"""
from __future__ import annotations
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_engine.bridge import DEFAULT_BUILD, binaries_present            # noqa: E402
from ai_engine.rag.config import COLLECTIONS, DEFAULT_INDEX_DIR, EQUIPMENT_KEYWORDS, MANIFEST_FILE  # noqa: E402
from ai_engine.scenarios import SCENARIOS, run_scenario                # noqa: E402
from ai_engine.live import FAULT_CHOICES, LiveConfig, LiveMonitorSession  # noqa: E402

st.set_page_config(page_title="MineOps AI", page_icon="⛏️", layout="wide")


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading knowledge index…")
def load_retriever(index_dir: str):
    from ai_engine.rag.retriever import Retriever
    return Retriever.load(index_dir)


def try_retriever(index_dir: str):
    try:
        return load_retriever(index_dir), None
    except Exception as e:  # missing / out-of-sync index
        return None, str(e)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⛏️ MineOps AI")
st.sidebar.caption("Simulated equipment only. Not connected to any physical machine.")
index_dir = st.sidebar.text_input("Index directory", str(DEFAULT_INDEX_DIR))
retriever, index_err = try_retriever(index_dir)
if retriever:
    st.sidebar.success(f"Index loaded: {len(retriever.chunks):,} chunks")
else:
    st.sidebar.error("Index not loaded")
    st.sidebar.caption(index_err)
cpp_ok = binaries_present(DEFAULT_BUILD)
(st.sidebar.success if cpp_ok else st.sidebar.warning)(
    "C++ twin + decision engine found" if cpp_ok else "C++ binaries not built (simulation tab disabled)")
if st.sidebar.button("Reload index"):
    load_retriever.clear()
    st.rerun()

tab_search, tab_sim, tab_live, tab_test, tab_index = st.tabs(
    ["🔎 Knowledge search", "🚚 Closed-loop simulation", "📡 Live monitoring", "✅ Pipeline self-test", "📚 Index overview"])


# ------------------------------------------------------------------ 1. knowledge search
with tab_search:
    st.subheader("Search the engineering knowledge base")
    if not retriever:
        st.info("Build the index first: `python -m ai_engine.rag.build_index --docs data/raw_docs --out data/index`")
    else:
        present = sorted({c.collection for c in retriever.chunks})
        c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
        query = c1.text_input("Query", "hydraulic pressure dropping while oil temperature rising")
        colls = c2.multiselect("Collections", sorted(set(COLLECTIONS) | set(present)), default=present)
        equip = c3.selectbox("Equipment filter", ["(any)"] + list(EQUIPMENT_KEYWORDS))
        k = c4.number_input("Top k", 1, 20, 5)
        o1, o2 = st.columns(2)
        only_formula = o1.checkbox("Only chunks containing formulas")
        only_ocr = o2.checkbox("Only OCR (scanned/handwritten) chunks")
        if query.strip():
            t0 = time.time()
            hits = retriever.search(query, k=int(k) * (4 if (only_formula or only_ocr) else 1),
                                    collections=colls or None, equipment=None if equip == "(any)" else equip)
            if only_formula:
                hits = [h for h in hits if h.chunk.has_formula]
            if only_ocr:
                hits = [h for h in hits if h.chunk.parse_method == "ocr"]
            hits = hits[: int(k)]
            st.caption(f"{len(hits)} result(s) in {(time.time() - t0) * 1000:.0f} ms")
            for i, h in enumerate(hits, 1):
                c = h.chunk
                badges = [f"`{c.collection}`", f"p.{c.page}", f"parsed: **{c.parse_method}**"]
                if c.parse_method == "ocr":
                    badges.append(f"OCR confidence {c.ocr_confidence:.0f}%")
                if c.has_formula:
                    badges.append("ƒ formula")
                if c.equipment:
                    badges.append("equipment: " + ", ".join(c.equipment))
                with st.expander(f"{i}. {c.doc_title}, p.{c.page}  ·  score {h.score:.4f}", expanded=i <= 2):
                    st.markdown(" · ".join(badges))
                    st.text(c.text)
                    if c.units:
                        st.caption("Units detected: " + ", ".join(c.units))
                    st.caption(f"Source file: {c.source_path}  ·  dense rank {h.dense_rank}, BM25 rank {h.bm25_rank}")
            if not hits:
                st.warning("No matching chunks. Try different words or widen the filters.")


# ------------------------------------------------------------------ 2. simulation
def _timeline(events):
    rows = []
    for e in events:
        kind = e["event"]
        if kind == "anomaly_detected":
            detail = f"kinds={e['kinds']}, coolant residual={e.get('residual_c')}"
        elif kind == "diagnosis":
            d = e["diagnosis"]
            detail = f"{d['primary_hypothesis']} (model-estimated confidence {d['confidence']})"
        elif kind == "decision":
            detail = f"{e['action_type']} {e['params']} → {e['decision']}"
        elif kind == "human_decision":
            detail = "approved" if e["approved"] else "denied"
        elif kind == "verification":
            detail = f"{e['verification_status']}: {e.get('reason')}"
        else:
            detail = json.dumps({k: v for k, v in e.items() if k not in ("t", "event")}, default=str)[:200]
        rows.append({"t (s)": round(e["t"]), "event": kind, "detail": detail})
    return pd.DataFrame(rows)


with tab_sim:
    st.subheader("Fault injection → diagnosis → validated action → verification")
    st.caption("AI proposes → deterministic C++ validates → controller executes → twin verifies → agent reassesses.")
    if not cpp_ok:
        st.warning("The C++ twin and decision engine are not built. Build `cpp/` first (see README), then reload.")
    else:
        names = list(SCENARIOS)
        s1, s2, s3 = st.columns([3, 2, 2])
        name = s1.selectbox("Scenario", names, format_func=lambda n: n.replace("_", " ").title())
        use_gemini = s2.checkbox("Use Gemini instead of the scripted test double",
                                 disabled=not os.environ.get("GEMINI_API_KEY"),
                                 help="Needs GEMINI_API_KEY in the environment.")
        approver_mode = s3.radio("Simulated human approver", ["Approve", "Deny"], horizontal=True,
                                 help="Controls the simulated operator for actions that need human approval.")
        sc = SCENARIOS[name]
        st.info(f"**{sc.description}**  \nThrottle {sc.throttle}, ambient {sc.ambient_c} °C, grade {sc.grade}, "
                f"fault: `{sc.fault['type'] + ' @ severity ' + str(sc.fault['severity']) if sc.fault else 'none'}`")
        use_rag = st.checkbox("Let the agent search the knowledge index", value=retriever is not None,
                              disabled=retriever is None)
        if st.button("▶ Run scenario", type="primary"):
            llm = None
            if use_gemini:
                from ai_engine.agent.llm import GeminiClient
                llm = GeminiClient()
            approver = (lambda p, d: True) if approver_mode == "Approve" else (lambda p, d: False)
            with st.spinner("Running simulation (warm-up, fault, investigation)…"):
                with tempfile.TemporaryDirectory() as td:
                    res = run_scenario(sc, llm=llm, retriever=retriever if use_rag else None, approver=approver,
                                       audit_path=Path(td) / "audit.jsonl", capture_history_s=7200.0)
                    audit = [json.loads(x) for x in (Path(td) / "audit.jsonl").read_text().splitlines() if x.strip()]
            st.session_state["sim_result"] = (res, audit)

        if "sim_result" in st.session_state:
            res, audit = st.session_state["sim_result"]
            rep = res["report"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Scenario", res["scenario"].replace("_", " "))
            m2.metric("Anomaly detected", "yes" if res["anomaly_detected"] else "no")
            m3.metric("False alarm at baseline", "yes" if res["baseline_false_alarm"] else "no")
            m4.metric("Final status", rep["final_status"].replace("_", " ").title() if rep else "No investigation")

            hist = pd.DataFrame(res.get("history", []))
            if not hist.empty:
                hist = hist.set_index("t")
                g1, g2 = st.columns(2)
                g1.markdown("**Coolant temperature (°C)**")
                g1.line_chart(hist[["coolant_c"]])
                g2.markdown("**Oil pressure (kPa)**")
                g2.line_chart(hist[["oil_kpa"]])
                g3, g4 = st.columns(2)
                g3.markdown("**Load limit and applied load**")
                g3.line_chart(hist[["load_limit", "load_applied"]])
                g4.markdown("**Fan, engine rpm**")
                g4.line_chart(hist[["fan"]])

            if rep:
                st.markdown("### Investigation timeline")
                st.dataframe(_timeline(rep["events"]), hide_index=True)
                for e in rep["events"]:
                    if e["event"] == "diagnosis":
                        d = e["diagnosis"]
                        with st.expander(f"Diagnosis, attempt {e['attempt']}: {d['primary_hypothesis']}"):
                            st.write(d)
                            st.caption("Tools used: " + ", ".join(e.get("tools_used", [])) or "none")
                            if d.get("citations"):
                                st.markdown("**Knowledge-base citations:** " + "; ".join(map(str, d["citations"])))
                    if e["event"] == "decision":
                        with st.expander(f"Decision {e['action_id']}: {e['action_type']} → {e['decision']}"):
                            st.write("Reasons:", e.get("reasons"))
                            st.write("Rule trace:", e.get("rule_trace"))
            else:
                st.success("No anomaly was raised, so no investigation ran (expected for the healthy-machine confounder).")

            with st.expander("Ground truth (evaluation only, never shown to the agent)"):
                st.json(res["ground_truth"])
            with st.expander(f"Decision-engine audit log ({len(audit)} rows)"):
                st.dataframe(pd.DataFrame(audit), hide_index=True)


# ------------------------------------------------------------------ 3. live monitoring
with tab_live:
    st.subheader("Live monitoring: the agent watches a streaming machine")
    st.caption("Operating conditions drift randomly, a fault may appear at a random moment, and the monitor checks every "
               "new reading. When an anomaly persists, the agent investigates through the same closed loop as above. "
               "The injected fault is shown to you only; the agent never sees it.")
    if not cpp_ok:
        st.warning("The C++ twin and decision engine are not built. Build `cpp/` first (see README), then reload.")
    else:
        l1, l2, l3, l4 = st.columns(4)
        minutes = l1.slider("Wall-clock minutes", 1.0, 10.0, 3.0, 0.5)
        speed = l2.select_slider("Speed (simulated s per real s)", options=[1, 5, 10, 20, 30], value=10)
        fault_mode = l3.selectbox("Fault", FAULT_CHOICES, help="'random' may also inject nothing.")
        seed = l4.number_input("Seed", 1, 9999, 7, help="Same seed = same random drift and fault timing.")
        l5, l6, l7 = st.columns(3)
        fast = l5.checkbox("Run as fast as possible (no pacing)", value=False)
        live_gemini = l6.checkbox("Use Gemini", disabled=not os.environ.get("GEMINI_API_KEY"), key="live_gemini")
        live_approver = l7.radio("Simulated operator", ["Approve", "Deny"], horizontal=True, key="live_approver")
        go = st.button("▶ Start live monitoring", type="primary")
        st.caption("To stop early, click any control or press Stop in the Streamlit menu. "
                   "While the agent investigates, the stream pauses until it finishes.")

        status_box = st.empty()
        m_cols = st.columns(5)
        metric_boxes = [c.empty() for c in m_cols]
        prog = st.progress(0.0)
        chart_c, chart_o = st.columns(2)
        coolant_box, oil_box = chart_c.empty(), chart_o.empty()
        load_box = st.empty()
        log_box = st.empty()

        if go:
            cfg = LiveConfig(duration_s=minutes * 60 * speed, sim_s_per_tick=float(speed),
                             tick_real_s=0.0 if fast else 1.0, seed=int(seed), fault_mode=fault_mode)
            llm = None
            if live_gemini:
                from ai_engine.agent.llm import GeminiClient
                llm = GeminiClient()
            session = LiveMonitorSession(
                cfg, llm=llm, retriever=retriever,
                approver=(lambda p, d: True) if live_approver == "Approve" else (lambda p, d: False))
            gen = session.run()
            rows, log, reports = [], [], []
            try:
                for e in gen:
                    kind = e["type"]
                    if kind in ("tick", "investigation_done"):
                        exp = e.get("expected_coolant_c")
                        for r in e.get("rows", []):
                            rows.append({**r, "expected_coolant_c": exp if exp is not None else r["coolant_c"]})
                        rows = rows[-1200:]
                    if kind == "fault_injected":
                        log.append(f"t={e['t']:.0f}s  SCENARIO: injected {e['fault_type']} (severity {e['severity']}), hidden from the agent")
                        status_box.warning("Scenario injected a fault (hidden from the agent)")
                    elif kind == "investigation_started":
                        log.append(f"t={e['t']:.0f}s  anomaly persisted: {', '.join(e['kinds'])}. Agent investigating (#{e['n']})")
                        status_box.error(f"🔎 Agent investigating: {', '.join(e['kinds'])}")
                    elif kind == "investigation_done":
                        rep = e["report"]
                        reports.append(rep)
                        for ev in rep["events"]:
                            if ev["event"] == "diagnosis":
                                log.append(f"     diagnosis: {ev['diagnosis']['primary_hypothesis'][:140]}")
                            elif ev["event"] == "decision":
                                log.append(f"     decision: {ev['action_type']} {ev['params']} → {ev['decision']} {ev.get('reasons') or ''}")
                            elif ev["event"] == "verification":
                                log.append(f"     verification: {ev['verification_status']}")
                        log.append(f"t={e['t']:.0f}s  investigation closed: {rep['final_status']}")
                    elif kind == "tick":
                        fresh = [a for a in e["anomalies"] if a["kind"] not in e["handled_kinds"]]
                        if e["anomalies"] and not fresh:
                            status_box.info("⚠️ Known anomaly persists (already investigated)")
                        elif e["anomalies"]:
                            status_box.warning(f"⚠️ Anomaly: {', '.join(a['kind'] for a in e['anomalies'])}  (streak {e['streak']})")
                        elif e["streak"] == 0 and not log:
                            status_box.success("✅ Normal operation")
                        if rows:
                            last = rows[-1]
                            vals = [("Coolant °C", f"{last['coolant_c']:.1f}"),
                                    ("Residual °C", "n/a" if e["coolant_residual_c"] is None else f"{e['coolant_residual_c']:+.1f}"),
                                    ("Oil kPa", f"{last['oil_kpa']:.0f}"),
                                    ("Load / limit", f"{last['load_applied']:.2f} / {last['load_limit']:.2f}"),
                                    ("State", last["state"])]
                            for box, (lab, v) in zip(metric_boxes, vals):
                                box.metric(lab, v)
                        prog.progress(min(1.0, e["tick"] / e["n_ticks"]))
                        if e["tick"] % 2 == 0 and rows:
                            df = pd.DataFrame(rows).set_index("t")
                            coolant_box.line_chart(df[["coolant_c", "expected_coolant_c"]], height=230)
                            oil_box.line_chart(df[["oil_kpa"]], height=230)
                            load_box.line_chart(df[["load_applied", "load_limit"]], height=150)
                            if log:
                                log_box.code("\n".join(log[-14:]), language=None)
                    elif kind == "end":
                        st.session_state["live_summary"] = {
                            "investigations": e["investigations"],
                            "ground_truth_faults": [f["type"] for f in e["ground_truth"]["faults"]],
                            "statuses": [r["final_status"] for r in reports]}
                        if rows:
                            df = pd.DataFrame(rows).set_index("t")
                            coolant_box.line_chart(df[["coolant_c", "expected_coolant_c"]], height=230)
                            oil_box.line_chart(df[["oil_kpa"]], height=230)
                            load_box.line_chart(df[["load_applied", "load_limit"]], height=150)
                        if log:
                            log_box.code("\n".join(log[-30:]), language=None)
                        prog.progress(1.0)
                        status_box.success("Monitoring finished")
            finally:
                gen.close()   # shuts down the C++ processes even if the page is interrupted

        if "live_summary" in st.session_state:
            s_ = st.session_state["live_summary"]
            with st.expander("Last live run: summary (ground truth revealed)", expanded=True):
                st.write(f"Injected faults (ground truth): **{s_['ground_truth_faults'] or 'none'}**")
                st.write(f"Agent investigations: **{s_['investigations']}**, outcomes: {s_['statuses'] or 'none'}")


# ------------------------------------------------------------------ 3. self-test
def run_selftest():
    rows = []

    def add(name, ok, detail=""):
        rows.append({"check": name, "result": "PASS" if ok is True else ("INFO" if ok is None else "FAIL"),
                     "detail": detail})

    d = Path(index_dir)
    files = ["faiss.index", "chunks.pkl", "bm25.pkl", "embedder.pkl"]
    missing = [f for f in files if not (d / f).exists()]
    add("Index artifacts present", not missing, f"missing: {missing}" if missing else ", ".join(files))
    r, err = try_retriever(index_dir)
    add("Index loads and faiss/chunks are in sync", r is not None,
        f"{len(r.chunks):,} chunks" if r else str(err))
    if r:
        colls = Counter(c.collection for c in r.chunks)
        legacy = [c for c in colls if c not in COLLECTIONS]
        add("Only current collections in index", not legacy,
            f"found: {dict(colls)}" + (f" - legacy/unknown: {legacy}; rebuild the index" if legacy else ""))
        methods = Counter(c.parse_method for c in r.chunks)
        add("Parse methods recorded", None, f"text={methods.get('text', 0):,}, ocr={methods.get('ocr', 0):,}")
        for q in ["hydraulic pressure dropping oil temperature rising", "coolant temperature rising radiator",
                  "formula for power torque angular velocity"]:
            hits = r.search(q, k=3)
            top = f"{hits[0].citation} (score {hits[0].score:.3f})" if hits else "no hits"
            add(f"Retrieval: “{q}”", bool(hits), top)
        add("Formula chunks present", any(c.has_formula for c in r.chunks),
            f"{sum(c.has_formula for c in r.chunks):,} formula chunks")
    ok_cpp = binaries_present(DEFAULT_BUILD)
    add("C++ binaries built", ok_cpp, str(DEFAULT_BUILD))
    if ok_cpp:
        expected = {"cooling_degradation": "MITIGATED_PENDING_INSPECTION",
                    "sensor_drift": "RECOMMENDATION_ISSUED",
                    "high_load_no_fault": None}
        for n, want in expected.items():
            try:
                res = run_scenario(SCENARIOS[n], retriever=r)
                got = res["report"]["final_status"] if res["report"] else None
                add(f"Closed loop: {n}", got == want and not res["baseline_false_alarm"],
                    f"final={got}, expected={want}")
            except Exception as e:
                add(f"Closed loop: {n}", False, repr(e))
    return pd.DataFrame(rows)


with tab_test:
    st.subheader("Pipeline self-test")
    st.caption("Checks the index, retrieval, the C++ binaries, and three end-to-end closed-loop scenarios.")
    if st.button("Run self-test", type="primary"):
        with st.spinner("Running checks…"):
            st.session_state["selftest"] = run_selftest()
    if "selftest" in st.session_state:
        df = st.session_state["selftest"]
        n_fail = int((df["result"] == "FAIL").sum())
        (st.error if n_fail else st.success)(f"{n_fail} check(s) failed" if n_fail else "All checks passed")
        st.dataframe(df, hide_index=True)


# ------------------------------------------------------------------ 4. index overview
with tab_index:
    st.subheader("Knowledge index")
    if not retriever:
        st.info("No index loaded.")
    else:
        mf = Path(index_dir) / MANIFEST_FILE
        if mf.exists():
            man = json.loads(mf.read_text())
            a, b, c, d_ = st.columns(4)
            a.metric("Documents", man.get("n_documents"))
            b.metric("Chunks", f"{man.get('n_chunks', 0):,}")
            c.metric("Formula chunks", f"{man.get('formula_chunks', 0):,}")
            d_.metric("OCR chunks", f"{man.get('chunks_per_parse_method', {}).get('ocr', 0):,}")
            st.caption(f"Built {man.get('built_utc')} · embedder {man.get('embedder')}")
        df = pd.DataFrame([{"document": c.doc_title, "collection": c.collection, "method": c.parse_method,
                            "formula": c.has_formula, "chars": len(c.text)} for c in retriever.chunks])
        left, right = st.columns(2)
        left.markdown("**Chunks per collection**")
        left.bar_chart(df["collection"].value_counts())
        right.markdown("**Chunks per parse method**")
        right.bar_chart(df["method"].value_counts())
        per_doc = (df.groupby(["document", "collection"]).agg(chunks=("chars", "size"), avg_chars=("chars", "mean"),
                                                              ocr_chunks=("method", lambda s: int((s == "ocr").sum())),
                                                              formula_chunks=("formula", "sum"))
                   .reset_index().sort_values("chunks", ascending=False))
        per_doc["avg_chars"] = per_doc["avg_chars"].round(0)
        st.markdown("**Per document**")
        st.dataframe(per_doc, hide_index=True)
