"""python -m ai_engine.demo [scenario|all] [--gemini] [--index data/index]"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .bridge import REPO
from .scenarios import SCENARIOS, run_scenario


def pick_index(arg):
    for cand in ([Path(arg)] if arg else []) + [REPO / "data" / "index", REPO / "data" / "index_seed"]:
        if (cand / "faiss.index").exists():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="cooling_degradation", choices=list(SCENARIOS) + ["all"])
    ap.add_argument("--gemini", action="store_true", help="use Gemini (needs GEMINI_API_KEY) instead of the scripted test double")
    ap.add_argument("--index", default=None)
    ap.add_argument("--deny", action="store_true", help="simulated human denies operational approvals")
    args = ap.parse_args()

    retriever = None
    idx = pick_index(args.index)
    if idx:
        from .rag.retriever import Retriever
        retriever = Retriever.load(idx)
        print(f"[knowledge index] {idx}")
    llm = None
    if args.gemini:
        from .agent.llm import GeminiClient
        llm = GeminiClient()
    approver = (lambda p, d: False) if args.deny else (lambda p, d: True)

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for n in names:
        sc = SCENARIOS[n]
        print(f"\n=== {sc.name}: {sc.description}")
        res = run_scenario(sc, llm=llm, retriever=retriever, approver=approver)
        print(f"anomaly detected: {res['anomaly_detected']}   ground-truth faults: {[f['type'] for f in res['ground_truth']['faults']]}")
        if res["report"]:
            for e in res["report"]["events"]:
                extra = {k: v for k, v in e.items() if k not in ("t", "event", "rule_trace", "diagnosis")}
                if e["event"] == "diagnosis":
                    extra = {"hypothesis": e["diagnosis"]["primary_hypothesis"], "conf(model est.)": e["diagnosis"]["confidence"],
                             "citations": e["diagnosis"]["citations"]}
                print(f"  t={e['t']:7.0f}s  {e['event']:<22} {json.dumps(extra, default=str)[:230]}")
            print(f"  -> FINAL: {res['report']['final_status']}")


if __name__ == "__main__":
    main()
