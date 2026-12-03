"""Live monitoring from the terminal.

  python -m ai_engine.live_monitor --minutes 3 --speed 10 --fault random --seed 7
  python -m ai_engine.live_monitor --minutes 2 --fault cooling_degradation --gemini
  python -m ai_engine.live_monitor --fast --fault none          # no pacing; quick false-alarm check

--minutes  wall-clock minutes to run     --speed  simulated seconds per real second (10 => 3 real min = 30 sim min)
"""
from __future__ import annotations
import argparse
import json

from .demo import pick_index
from .live import FAULT_CHOICES, LiveConfig, LiveMonitorSession


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=10.0, help="simulated seconds advanced per real second")
    ap.add_argument("--fault", default="random", choices=FAULT_CHOICES)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fast", action="store_true", help="do not pace to wall-clock")
    ap.add_argument("--gemini", action="store_true")
    ap.add_argument("--deny", action="store_true", help="simulated operator denies approvals")
    ap.add_argument("--index", default=None)
    ap.add_argument("--every", type=int, default=5, help="print every Nth tick")
    a = ap.parse_args()

    retriever = None
    idx = pick_index(a.index)
    if idx:
        from .rag.retriever import Retriever
        retriever = Retriever.load(idx)
    llm = None
    if a.gemini:
        from .agent.llm import GeminiClient
        llm = GeminiClient()

    cfg = LiveConfig(duration_s=a.minutes * 60 * a.speed, sim_s_per_tick=a.speed,
                     tick_real_s=0.0 if a.fast else 1.0, seed=a.seed, fault_mode=a.fault)
    session = LiveMonitorSession(cfg, llm=llm, retriever=retriever,
                                 approver=(lambda p, d: False) if a.deny else (lambda p, d: True))
    print(f"Live monitoring: {a.minutes:g} min wall-clock, {a.speed:g}x, fault mode '{a.fault}', seed {a.seed}")
    try:
        for e in session.run():
            t = e["type"]
            if t == "tick":
                fresh = [x for x in e["anomalies"] if x["kind"] not in e["handled_kinds"]]
                if e["tick"] % a.every == 0 or fresh:
                    r = e["rows"][-1] if e["rows"] else {}
                    res = e["coolant_residual_c"]
                    flag = ("  ! " + ",".join(x["kind"] for x in e["anomalies"]) + (" (already handled)" if e["anomalies"] and not fresh else "")) if e["anomalies"] else ""
                    print(f"[{e['tick']:4d}/{e['n_ticks']}] t={e['t']:6.0f}s coolant {r.get('coolant_c', 0):6.1f}C "
                          f"(res {res if res is None else format(res, '+.1f')}) oil {r.get('oil_kpa', 0):5.0f}kPa "
                          f"load {r.get('load_applied', 0):.2f}/{r.get('load_limit', 0):.2f} {r.get('state', '')}{flag}")
            elif t == "fault_injected":
                print(f"   >>> scenario: injected {e['fault_type']} severity {e['severity']} (hidden from the agent)")
            elif t == "investigation_started":
                print(f"   >>> agent investigating #{e['n']}: {e['kinds']}")
            elif t == "investigation_done":
                rep = e["report"]
                for ev in rep["events"]:
                    if ev["event"] == "diagnosis":
                        print(f"       diagnosis: {ev['diagnosis']['primary_hypothesis'][:110]}")
                    elif ev["event"] == "decision":
                        print(f"       decision: {ev['action_type']} {ev['params']} -> {ev['decision']} {ev.get('reasons')}")
                    elif ev["event"] == "verification":
                        print(f"       verification: {ev['verification_status']}")
                print(f"   <<< closed: {rep['final_status']}")
            elif t == "end":
                print(f"Done. Investigations: {e['investigations']}. Ground-truth faults: "
                      f"{[f['type'] for f in e['ground_truth']['faults']]}")
    except KeyboardInterrupt:
        session.stop()
        print("stopped")


if __name__ == "__main__":
    main()
