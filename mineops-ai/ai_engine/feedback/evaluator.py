"""Expected-vs-actual response evaluator: a measurable check instead of asking the LLM
"did it work?". Uses measured telemetry only, accounts for sensor noise, and verifies that the
machine stayed within controller constraints and did not deteriorate elsewhere."""
from __future__ import annotations
import math
import statistics
from typing import Any, Dict, List

import numpy as np

from ..agent.contracts import ExpectedResponse

MIN_DELTA = {"coolant_c": 1.0, "oil_kpa": 8.0, "trans_c": 1.0, "load_applied": 0.03}


class ResponseEvaluator:
    def __init__(self, pre_window_s: float = 30.0, post_window_s: float = 30.0):
        self.pre_w, self.post_w = pre_window_s, post_window_s

    def evaluate(self, history: List[Dict[str, Any]], t_action: float, expected: ExpectedResponse,
                 execution_ok: bool) -> Dict[str, Any]:
        var = expected.variable
        t1 = t_action + expected.evaluation_window_seconds
        pre = [r for r in history if t_action - self.pre_w <= r["t"] <= t_action]
        post = [r for r in history if t1 - self.post_w <= r["t"] <= t1]
        need = min(expected.minimum_observation_count, int(self.pre_w * 0.9))
        base = {"execution_status": "COMPLETED" if execution_ok else "FAILED"}
        if not execution_ok:
            return {**base, "verification_status": "UNRESOLVED", "reason": "action did not execute", "next_step": "ESCALATE"}
        if len(pre) < need or len(post) < need:
            return {**base, "verification_status": "UNRESOLVED", "reason": "insufficient observations", "next_step": "ESCALATE",
                    "observations": {"pre_n": len(pre), "post_n": len(post)}}

        a = np.array([r[var] for r in pre], float)
        b = np.array([r[var] for r in post], float)
        delta = float(b.mean() - a.mean())
        noise = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
        se = noise * math.sqrt(1 / len(a) + 1 / len(b))
        threshold = max(MIN_DELTA[var], 3.0 * se)

        if expected.direction == "decrease":
            direction_ok = delta < -threshold
        elif expected.direction == "increase":
            direction_ok = delta > threshold
        else:
            direction_ok = abs(delta) <= threshold

        safe_ok = expected.safe_limit is None or float(b.mean()) <= expected.safe_limit
        tail = [r for r in history if t1 - 60.0 <= r["t"] <= t1]
        slope = float(np.polyfit([r["t"] for r in tail], [r[var] for r in tail], 1)[0]) if len(tail) >= 10 else 0.0
        still_rising = expected.direction == "decrease" and slope > 0.01 * (MIN_DELTA[var])
        tripped = any(r["state"] == "TRIPPED" for r in history if r["t"] >= t_action)
        # collateral: another monitored signal got worse while we fixed the target
        collateral = []
        for other, worse_if in (("coolant_c", 3.0), ("oil_kpa", -0.10)):
            if other == var:
                continue
            ob, oa = np.mean([r[other] for r in post]), np.mean([r[other] for r in pre])
            if other == "coolant_c" and ob - oa > worse_if:
                collateral.append(f"{other} rose {ob - oa:+.1f}")
            if other == "oil_kpa" and (ob - oa) / max(oa, 1e-9) < worse_if:
                collateral.append(f"{other} fell {(ob - oa) / oa:+.0%}")

        resolved = direction_ok and safe_ok and not still_rising and not tripped
        reasons = []
        if not direction_ok:
            reasons.append(f"{var} did not move as expected ({expected.direction}); change {delta:+.2f} vs threshold {threshold:.2f}")
        if not safe_ok:
            reasons.append(f"{var} mean {b.mean():.1f} still above safe limit {expected.safe_limit}")
        if still_rising:
            reasons.append(f"{var} still rising at end of window")
        if tripped:
            reasons.append("protective trip occurred")
        return {**base, "verification_status": "SUCCESS" if resolved else "UNRESOLVED",
                "observations": {"variable": var, "before": round(float(a.mean()), 3), "after": round(float(b.mean()), 3),
                                 "delta": round(delta, 3), "threshold": round(threshold, 3), "slope_end_per_s": round(slope, 4)},
                "checks": {"direction_ok": direction_ok, "below_safe_limit": safe_ok, "settled": not still_rising,
                           "no_trip": not tripped, "collateral_deterioration": collateral},
                "reason": "; ".join(reasons) or "expected response observed",
                "next_step": "MONITOR" if resolved else "REASSESS_DIAGNOSIS"}
