"""Tools the Mining Engineer Agent may call. All are READ-ONLY: none can change equipment state.

The agent's only route to an intervention is the typed `proposed_action` in its final output,
which the orchestrator forwards to the C++ decision engine. (The spec's propose_intervention /
get_action_status / get_intervention_result are handled by the orchestrator, not exposed as tools.)
"""
from __future__ import annotations
import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..monitoring.detector import ConditionMonitor

# --- validated engineering calculations (whitelist; no eval) -------------------------------------
def hydraulic_power_kw(dp_bar: float, q_lpm: float) -> Dict[str, Any]:
    p = dp_bar * q_lpm / 600.0
    return {"result": round(p, 3), "unit": "kW", "formula": "P_h[kW] = dp[bar] * Q[L/min] / 600",
            "assumptions": "incompressible fluid, steady flow, losses ignored"}


def steady_state_coolant_c(q_engine_kw: float, ua_kw_per_k: float, ambient_c: float) -> Dict[str, Any]:
    if ua_kw_per_k <= 0:
        raise ValueError("ua must be > 0")
    return {"result": round(ambient_c + q_engine_kw / ua_kw_per_k, 2), "unit": "degC",
            "formula": "T_c = T_amb + Q_engine / UA", "assumptions": "lumped single mass, constant UA"}


def cylinder_force_kn(p_bar: float, area_cm2: float) -> Dict[str, Any]:
    return {"result": round(p_bar * 1e5 * area_cm2 * 1e-4 / 1e3, 3), "unit": "kN",
            "formula": "F = p * A", "assumptions": "friction and back-pressure ignored"}


CALCULATIONS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "hydraulic_power_kw": hydraulic_power_kw,
    "steady_state_coolant_c": steady_state_coolant_c,
    "cylinder_force_kn": cylinder_force_kn,
}


class ToolBox:
    def __init__(self, twin, monitor: ConditionMonitor, retriever=None):
        self.twin, self.monitor, self.retriever = twin, monitor, retriever
        self.tools: Dict[str, Callable[..., Any]] = {
            "get_machine_state": self.get_machine_state,
            "get_telemetry_history": self.get_telemetry_history,
            "run_anomaly_analysis": self.run_anomaly_analysis,
            "cross_check_sensors": self.cross_check_sensors,
            "search_engineering_knowledge": self.search_engineering_knowledge,
            "calculate_engineering_parameters": self.calculate_engineering_parameters,
        }

    def describe(self) -> List[Dict[str, str]]:
        return [{"name": n, "doc": (f.__doc__ or "").strip().split("\n")[0]} for n, f in self.tools.items()]

    def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self.tools:
            return {"error": f"unknown tool {name!r}", "available": list(self.tools)}
        try:
            return self.tools[name](**(args or {}))
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}
        except Exception as e:  # tool failures must not crash the loop
            return {"error": f"{type(e).__name__}: {e}"}

    # ---------------------------------------------------------------- tools
    def get_machine_state(self) -> Dict[str, Any]:
        """Latest measured telemetry, controller state and active load limit."""
        r = self.twin.telemetry()
        return {"now_s": r["now_s"], "telemetry": r["telemetry"], "ambient_c": self.monitor.ambient_c}

    def get_telemetry_history(self, minutes: float = 30.0) -> Dict[str, Any]:
        """Summarise how key signals changed over the last N minutes (start, end, slope per minute)."""
        minutes = min(max(float(minutes), 1.0), 120.0)
        h = self.twin.history(minutes * 60.0)["history"]
        if len(h) < 5:
            return {"error": "insufficient history", "samples": len(h)}
        t = np.array([r["t"] for r in h])
        out: Dict[str, Any] = {"window_min": minutes, "samples": len(h), "signals": {}}
        for k in ("coolant_c", "oil_kpa", "load_applied", "fan", "trans_c", "speed_ms"):
            y = np.array([r[k] for r in h], dtype=float)
            slope = float(np.polyfit(t, y, 1)[0] * 60.0)
            out["signals"][k] = {"start": round(float(y[:5].mean()), 3), "end": round(float(y[-5:].mean()), 3),
                                 "min": round(float(y.min()), 3), "max": round(float(y.max()), 3),
                                 "slope_per_min": round(slope, 4)}
        lc = np.array([r["load_applied"] for r in h])
        out["load_changed_materially"] = bool(lc.max() - lc.min() > 0.1)
        return out

    def run_anomaly_analysis(self) -> Dict[str, Any]:
        """Model-based residual check against the nominal (fault-free) model for the current load and ambient."""
        a = self.monitor.analyse()
        return {"evaluated": a["evaluated"], "note": a.get("note"),
                "expected_coolant_c": a.get("expected_coolant_c"), "coolant_residual_c": a.get("coolant_residual_c"),
                "oil_residual_frac": a.get("oil_residual_frac"),
                "anomalies": [{"kind": x.kind, "severity": x.severity, "detail": x.detail} for x in a["anomalies"]],
                "stats": a.get("stats")}

    def cross_check_sensors(self) -> Dict[str, Any]:
        """Check whether the coolant reading is physically consistent with oil pressure and fan behaviour."""
        a = self.monitor.analyse()
        s = a.get("stats")
        if not s or "oil_residual_frac" not in a:
            return {"evaluated": False}
        oil_res = a["oil_residual_frac"]
        return {"evaluated": True,
                "oil_residual_frac": round(oil_res, 4),
                # measured oil pressure HIGHER than physics predicts for the measured coolant temperature
                # => the coolant reading is probably biased high
                "coolant_sensor_suspect": oil_res > 0.03,
                # measured oil pressure LOWER than predicted => lubrication problem
                "lubrication_suspect": oil_res < -0.10,
                "fan_speed": round(s["fan"], 3),
                "fan_limited": bool(s["coolant_c"] >= 95.0 and s["fan"] < 0.6)}

    def search_engineering_knowledge(self, query: str, k: int = 4, collections: Optional[List[str]] = None,
                                     equipment: Optional[str] = "haul_truck") -> Dict[str, Any]:
        """Hybrid (BM25 + dense) search of the engineering knowledge base; returns passages with citations."""
        if self.retriever is None:
            return {"error": "knowledge index not loaded", "hits": []}
        hits = self.retriever.search(query, k=min(int(k), 8), collections=collections, equipment=equipment)
        return {"hits": [{"citation": h.citation, "collection": h.chunk.collection,
                          "has_formula": h.chunk.has_formula, "text": h.text[:900]} for h in hits]}

    def calculate_engineering_parameters(self, calc: str, **kwargs) -> Dict[str, Any]:
        """Run a whitelisted engineering calculation (hydraulic_power_kw, steady_state_coolant_c, cylinder_force_kn)."""
        if calc not in CALCULATIONS:
            return {"error": f"unknown calculation {calc!r}", "available": list(CALCULATIONS)}
        return CALCULATIONS[calc](**{k: float(v) for k, v in kwargs.items()})
