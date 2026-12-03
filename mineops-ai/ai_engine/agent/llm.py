"""LLM backends. Both speak the same tiny JSON protocol (see engineer.SYSTEM_PROMPT):
    {"tool": "<name>", "args": {...}}   or   {"final": {...}}
so the agent is provider-agnostic.

* GeminiClient           - real backend (google-genai). NOT exercised in the offline test suite.
* ScriptedEngineerLLM    - deterministic stand-in that reasons only from tool results in the conversation;
                           used for tests and offline demos. It is a test double, not evidence of LLM quality.
"""
from __future__ import annotations
import json
import os
from typing import Any, Dict, List

Message = Dict[str, str]


class GeminiClient:
    def __init__(self, model: str | None = None, api_key: str | None = None, temperature: float = 0.2):
        from google import genai  # pip install google-genai
        self._types = __import__("google.genai.types", fromlist=["types"])
        self.client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")  # set GEMINI_MODEL to what your key supports
        self.temperature = temperature

    def complete(self, messages: List[Message]) -> str:
        prompt = "\n\n".join(f"[{m['role']}{':' + m['name'] if 'name' in m else ''}]\n{m['content']}" for m in messages)
        cfg = self._types.GenerateContentConfig(temperature=self.temperature, response_mime_type="application/json")
        return self.client.models.generate_content(model=self.model, contents=prompt, config=cfg).text


class ScriptedEngineerLLM:
    ORDER = ["get_machine_state", "run_anomaly_analysis", "cross_check_sensors",
             "get_telemetry_history", "search_engineering_knowledge"]

    def complete(self, messages: List[Message]) -> str:
        results: Dict[str, Any] = {}
        for m in messages:
            if m["role"] == "tool":
                results[m["name"]] = json.loads(m["content"])
        ctx = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        for tool in self.ORDER:
            if tool not in results:
                return json.dumps({"tool": tool, "args": self._args(tool, results)})
        return json.dumps({"final": self._decide(ctx, results)})

    @staticmethod
    def _args(tool: str, results: Dict[str, Any]) -> Dict[str, Any]:
        if tool == "get_telemetry_history":
            return {"minutes": 30}
        if tool == "search_engineering_knowledge":
            cc = results.get("cross_check_sensors", {})
            if cc.get("coolant_sensor_suspect"):
                q = "sensor reading disagrees with related signals verify with reference gauge"
            elif cc.get("lubrication_suspect"):
                q = "low engine oil pressure causes lubrication"
            else:
                q = "high coolant temperature haul truck radiator fan load causes"
            return {"query": q, "k": 3}
        return {}

    @staticmethod
    def _decide(ctx: Dict[str, Any], r: Dict[str, Any]) -> Dict[str, Any]:
        anoms = r["run_anomaly_analysis"].get("anomalies", [])
        real = [a for a in anoms if a["kind"] != "COOLANT_ABSOLUTE_HIGH"]
        cc = r["cross_check_sensors"]
        hist = r["get_telemetry_history"]
        state = r["get_machine_state"]["telemetry"]
        cites = [h["citation"] for h in r["search_engineering_knowledge"].get("hits", [])][:3]
        prev = ctx.get("previous_actions", [])
        unresolved = [p for p in prev if p.get("verification") == "UNRESOLVED"]
        res = r["run_anomaly_analysis"]
        evidence = []
        if res.get("coolant_residual_c") is not None:
            evidence.append(f"coolant residual vs nominal model: {res['coolant_residual_c']:+.1f} C "
                            f"(expected {res['expected_coolant_c']:.1f} C at load {res['stats']['load_applied']:.2f})")
        if cc.get("evaluated"):
            evidence.append(f"oil pressure residual vs coolant-consistent expectation: {cc['oil_residual_frac']:+.1%}")
            evidence.append(f"fan speed {cc['fan_speed']:.2f}")
        if "signals" in hist:
            evidence.append(f"coolant slope {hist['signals']['coolant_c']['slope_per_min']:+.2f} C/min over {hist['window_min']:.0f} min")
        for u in unresolved:
            evidence.append(f"previous {u['action_type']} did not resolve the condition")

        def diag(primary, alts, conf, status="possible_fault"):
            return {"primary_hypothesis": primary, "alternative_hypotheses": alts, "confidence": conf,
                    "evidence": evidence, "citations": cites, "status": status}

        if not real:
            return {"diagnosis": diag("No actionable fault: readings explained by operating load/ambient",
                                      ["Early-stage degradation below detection threshold"], 0.6, "detected_anomaly"),
                    "proposed_action": None}
        if cc.get("coolant_sensor_suspect"):
            return {"diagnosis": diag("Coolant temperature sensor drift",
                                      ["Cooling system degradation", "Abnormal engine loading"], 0.65),
                    "proposed_action": {"action_type": "RECOMMEND_INSPECTION", "params": {},
                                        "rationale": "Verify coolant temperature sensor against a reference gauge before acting on it"}}
        limit = float(state["load_limit"])
        safe = 98.0
        if cc.get("lubrication_suspect"):
            if unresolved:
                return {"diagnosis": diag("Lubrication degradation (load reduction insufficient)", ["Oil pump wear", "Oil dilution"], 0.6),
                        "proposed_action": {"action_type": "INITIATE_SIMULATED_SHUTDOWN", "params": {},
                                            "rationale": "Persistent low oil pressure after load reduction",
                                            "expected_response": {"variable": "load_applied", "direction": "decrease",
                                                                  "evaluation_window_seconds": 120}}}
            return {"diagnosis": diag("Lubrication degradation / low oil pressure", ["Oil dilution", "Pump wear", "Oil pressure sensor fault"], 0.6),
                    "proposed_action": {"action_type": "REDUCE_LOAD", "params": {"load_limit": round(max(0.4, limit - 0.35), 2)},
                                        "rationale": "Reduce engine load pending inspection",
                                        "expected_response": {"variable": "load_applied", "direction": "decrease",
                                                              "evaluation_window_seconds": 120}}}
        primary = "Fan drive limitation" if cc.get("fan_limited") else "Cooling system degradation (reduced heat rejection)"
        alts = ["Coolant temperature sensor bias", "Abnormal engine loading", "High ambient temperature"]
        if unresolved:
            return {"diagnosis": diag(primary + " - persisting after load reduction", alts, 0.55),
                    "proposed_action": {"action_type": "INITIATE_SIMULATED_SHUTDOWN", "params": {},
                                        "rationale": "Temperature not controlled by load reduction; stop for inspection",
                                        "expected_response": {"variable": "coolant_c", "direction": "decrease",
                                                              "evaluation_window_seconds": 300, "safe_limit": safe}}}
        return {"diagnosis": diag(primary, alts, 0.7),
                "proposed_action": {"action_type": "REDUCE_LOAD", "params": {"load_limit": round(max(0.4, limit - 0.35), 2)},
                                    "rationale": "Lower heat input so the cooling system can hold temperature",
                                    "expected_response": {"variable": "coolant_c", "direction": "decrease",
                                                          "evaluation_window_seconds": 300, "safe_limit": safe}}}
