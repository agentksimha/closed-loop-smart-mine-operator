"""Fault-injection scenarios shared by the demo and the end-to-end tests."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .agent.engineer import MiningEngineerAgent
from .agent.llm import ScriptedEngineerLLM
from .agent.tools import ToolBox
from .bridge import DEFAULT_BUILD, DecisionClient, TwinClient
from .feedback.orchestrator import InvestigationOrchestrator, auto_approve
from .monitoring.detector import ConditionMonitor


@dataclass
class Scenario:
    name: str
    description: str
    throttle: float = 0.85
    ambient_c: float = 30.0
    grade: float = 0.05
    fault: Optional[Dict[str, Any]] = None


SCENARIOS = {
    "cooling_degradation": Scenario("cooling_degradation", "Radiator capacity loss under normal haul load", 0.85, 30.0, 0.05,
                                    {"type": "cooling_degradation", "severity": 0.35, "ramp_s": 120}),
    "severe_cooling_degradation": Scenario("severe_cooling_degradation", "Larger capacity loss: load reduction alone is not enough", 0.85, 30.0, 0.05,
                                           {"type": "cooling_degradation", "severity": 0.6, "ramp_s": 120}),
    "high_load_no_fault": Scenario("high_load_no_fault", "Hot day, full throttle, healthy machine (confounder)", 1.0, 38.0, 0.05, None),
    "sensor_drift": Scenario("sensor_drift", "Coolant temperature sensor drifting high; physics unchanged", 0.85, 30.0, 0.05,
                             {"type": "coolant_sensor_drift", "severity": 0.7, "ramp_s": 120}),
    "lubrication_degradation": Scenario("lubrication_degradation", "Oil pressure loss", 0.85, 30.0, 0.05,
                                        {"type": "lubrication_degradation", "severity": 0.6, "ramp_s": 120}),
}


def run_scenario(sc: Scenario, llm=None, retriever=None, approver=auto_approve, seed: int = 1,
                 build_dir: Path = DEFAULT_BUILD, report_dir: Optional[Path] = None,
                 audit_path: Optional[Path] = None, warmup_s: float = 900.0, max_monitor_s: float = 3600.0) -> Dict[str, Any]:
    with TwinClient(build_dir, seed) as twin, DecisionClient(build_dir, audit_path) as decision:
        twin.configure(ambient_c=sc.ambient_c, grade=sc.grade, throttle=sc.throttle)
        twin.step(warmup_s)                          # reach thermal steady state before the fault
        monitor = ConditionMonitor(twin, sc.ambient_c)
        baseline = monitor.has_anomaly()
        if sc.fault:
            twin.inject_fault(**sc.fault)
        agent = MiningEngineerAgent(llm or ScriptedEngineerLLM(), ToolBox(twin, monitor, retriever))
        orch = InvestigationOrchestrator(twin, decision, agent, monitor, approver=approver, report_dir=report_dir)
        anomaly = orch.monitor_until_anomaly(max_s=max_monitor_s)
        out: Dict[str, Any] = {"scenario": sc.name, "baseline_false_alarm": baseline is not None,
                               "anomaly_detected": anomaly is not None, "report": None,
                               "ground_truth": twin.ground_truth()}
        if anomaly:
            out["report"] = orch.investigate(anomaly)
        out["final_telemetry"] = twin.telemetry()["telemetry"]
        return out
