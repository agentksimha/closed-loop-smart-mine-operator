"""Model-based condition monitoring (MVP, rule/residual based).

Compares measured signals with what the nominal (fault-free) physics model predicts for the
current load and ambient. This separates "hot because of load/ambient" from "hot for no reason".
It is a stand-in until the Isolation-Forest / classifier phase has a labelled telemetry dataset.
The oil-pressure expectation below mirrors the twin's documented lubrication model.
"""
from __future__ import annotations
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

OIL_KPA_RATED, RATED_RPM = 450.0, 1900.0


def expected_oil_kpa(rpm: float, coolant_c: float) -> float:
    visc = min(max(1.0 - 0.006 * (coolant_c - 90.0), 0.5), 1.3)
    return OIL_KPA_RATED * math.sqrt(max(rpm, 1.0) / RATED_RPM) * visc


@dataclass
class Anomaly:
    kind: str                      # COOLANT_HIGH_RESIDUAL | OIL_PRESSURE_LOW_RESIDUAL | COOLANT_ABSOLUTE_HIGH
    severity: str                  # WARNING | ALARM
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectorConfig:
    window_s: float = 30.0
    coolant_residual_c: float = 6.0
    coolant_warn_c: float = 98.0
    oil_residual_frac: float = 0.10
    max_load_std: float = 0.03        # skip evaluation during load transients


class ConditionMonitor:
    def __init__(self, twin, ambient_c: float, cfg: DetectorConfig = DetectorConfig()):
        self.twin, self.ambient_c, self.cfg = twin, ambient_c, cfg

    def window_stats(self, window_s: Optional[float] = None) -> Optional[Dict[str, float]]:
        w = window_s or self.cfg.window_s
        h = self.twin.history(w)["history"]
        if len(h) < 10:
            return None
        col = lambda k: [r[k] for r in h]
        return {"n": len(h), "coolant_c": statistics.fmean(col("coolant_c")),
                "oil_kpa": statistics.fmean(col("oil_kpa")), "rpm": statistics.fmean(col("rpm")),
                "load_applied": statistics.fmean(col("load_applied")),
                "load_std": statistics.pstdev(col("load_applied")),
                "fan": statistics.fmean(col("fan")), "trans_c": statistics.fmean(col("trans_c")),
                "valid": all(r["valid"] for r in h), "state": h[-1]["state"], "t": h[-1]["t"]}

    def expected_coolant(self, load: float) -> float:
        return self.twin.nominal_model(load, self.ambient_c)["steady_coolant_c"]

    def analyse(self) -> Dict[str, Any]:
        s = self.window_stats()
        out: Dict[str, Any] = {"anomalies": [], "stats": s, "evaluated": s is not None}
        if s is None:
            return out
        if s["state"] in ("DERATED", "TRIPPED"):
            out["anomalies"].append(Anomaly("PROTECTIVE_DERATE_ACTIVE", "ALARM", {"controller_state": s["state"]}))
        if s["load_std"] > self.cfg.max_load_std:
            out["note"] = "load transient - residual checks skipped"
            return out
        exp = self.expected_coolant(s["load_applied"])
        res = s["coolant_c"] - exp
        out["expected_coolant_c"], out["coolant_residual_c"] = exp, res
        oil_exp = expected_oil_kpa(s["rpm"], s["coolant_c"])
        oil_res = (s["oil_kpa"] - oil_exp) / oil_exp
        out["expected_oil_kpa_given_measured_coolant"], out["oil_residual_frac"] = oil_exp, oil_res
        if res > self.cfg.coolant_residual_c:
            out["anomalies"].append(Anomaly("COOLANT_HIGH_RESIDUAL",
                                            "ALARM" if s["coolant_c"] >= self.cfg.coolant_warn_c else "WARNING",
                                            {"residual_c": round(res, 2), "expected_c": round(exp, 2),
                                             "measured_c": round(s["coolant_c"], 2)}))
        elif s["coolant_c"] >= self.cfg.coolant_warn_c:
            out["anomalies"].append(Anomaly("COOLANT_ABSOLUTE_HIGH", "WARNING",
                                            {"measured_c": round(s["coolant_c"], 2), "explained_by_load": True}))
        if oil_res < -self.cfg.oil_residual_frac:
            out["anomalies"].append(Anomaly("OIL_PRESSURE_LOW_RESIDUAL", "ALARM",
                                            {"residual_frac": round(oil_res, 3)}))
        return out

    def has_anomaly(self) -> Optional[Dict[str, Any]]:
        a = self.analyse()
        # a coolant that is merely high because of load is not an actionable fault
        real = [x for x in a["anomalies"] if x.kind != "COOLANT_ABSOLUTE_HIGH"]
        return a if real else None
