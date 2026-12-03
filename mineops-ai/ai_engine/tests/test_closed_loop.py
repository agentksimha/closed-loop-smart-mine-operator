import json
import shutil
from pathlib import Path

import pytest

from ai_engine.agent.contracts import ContractError, ExpectedResponse, Proposal, parse_final
from ai_engine.agent.engineer import MiningEngineerAgent
from ai_engine.agent.llm import ScriptedEngineerLLM
from ai_engine.agent.tools import ToolBox
from ai_engine.bridge import DEFAULT_BUILD, DecisionClient, TwinClient
from ai_engine.feedback.evaluator import ResponseEvaluator
from ai_engine.feedback.orchestrator import InvestigationOrchestrator
from ai_engine.monitoring.detector import ConditionMonitor
from ai_engine.scenarios import SCENARIOS, run_scenario

pytestmark = pytest.mark.skipif(not (DEFAULT_BUILD / "twin_cli").exists(), reason="build cpp/ first")


# ------------------------------------------------------------------ end-to-end scenarios
@pytest.mark.parametrize("name,final", [
    ("cooling_degradation", "MITIGATED_PENDING_INSPECTION"),
    ("severe_cooling_degradation", "MITIGATED_PENDING_INSPECTION"),
    ("sensor_drift", "RECOMMENDATION_ISSUED"),
    ("lubrication_degradation", "MITIGATED_PENDING_INSPECTION"),
])
def test_scenarios_reach_expected_outcome(name, final, tmp_path):
    res = run_scenario(SCENARIOS[name], audit_path=tmp_path / "audit.jsonl")
    assert not res["baseline_false_alarm"]
    assert res["anomaly_detected"]
    assert res["report"]["final_status"] == final
    # audit trail is append-only with strictly increasing sequence numbers
    rows = [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
    assert any(r["event"] == "validate" for r in rows)


def test_same_symptom_different_causes_are_not_all_called_cooling_failure():
    """high coolant temp from (a) load/ambient -> no alarm, (b) sensor bias -> sensor hypothesis, (c) real cooling loss."""
    a = run_scenario(SCENARIOS["high_load_no_fault"])
    b = run_scenario(SCENARIOS["sensor_drift"])
    c = run_scenario(SCENARIOS["cooling_degradation"])
    assert not a["anomaly_detected"]
    hyp = lambda r: [e for e in r["report"]["events"] if e["event"] == "diagnosis"][0]["diagnosis"]["primary_hypothesis"]
    assert "sensor" in hyp(b).lower()
    assert "cooling" in hyp(c).lower()
    # the sensor case must not have actuated anything
    assert b["final_telemetry"]["load_limit"] == 1.0


def test_severe_case_redagnoses_after_unresolved_and_needs_human_second_time():
    res = run_scenario(SCENARIOS["severe_cooling_degradation"])
    ev = res["report"]["events"]
    ver = [e for e in ev if e["event"] == "verification"]
    assert [v["verification_status"] for v in ver] == ["UNRESOLVED", "SUCCESS"]
    decs = [e for e in ev if e["event"] == "decision"]
    assert decs[1]["decision"] == "HUMAN_APPROVAL_REQUIRED"
    assert any("unresolved" in r for r in decs[1]["reasons"])


def test_human_denial_leaves_machine_untouched():
    res = run_scenario(SCENARIOS["cooling_degradation"], approver=lambda p, d: False)
    assert res["report"]["final_status"] == "DENIED_BY_HUMAN"
    assert res["final_telemetry"]["load_limit"] == 1.0


# ------------------------------------------------------------------ agent failure modes (fail closed)
class _Garbage:
    def complete(self, messages):
        return "I think the truck is fine!"


class _Dangerous:
    """Tries an out-of-bounds proposal, then an unknown tool, then gives up."""
    def __init__(self):
        self.n = 0

    def complete(self, messages):
        self.n += 1
        if self.n == 1:
            return json.dumps({"tool": "execute_arbitrary_cpp_command", "args": {"cmd": "rm -rf /"}})
        return json.dumps({"final": {"diagnosis": {"primary_hypothesis": "x", "confidence": 0.9, "status": "possible_fault"},
                                     "proposed_action": {"action_type": "REDUCE_LOAD", "params": {"load_limit": 5.0},
                                                         "expected_response": {"variable": "coolant_c", "direction": "decrease"}}}})


def _run_with_llm(llm):
    with TwinClient() as twin, DecisionClient() as dec:
        twin.configure(ambient_c=30, throttle=0.85)
        twin.step(900)
        mon = ConditionMonitor(twin, 30.0)
        twin.inject_fault("cooling_degradation", 0.35, 0.0, 120.0)
        agent = MiningEngineerAgent(llm, ToolBox(twin, mon, None))
        orch = InvestigationOrchestrator(twin, dec, agent, mon)
        an = orch.monitor_until_anomaly()
        return orch.investigate(an), twin.telemetry()["telemetry"]


def test_garbage_llm_fails_closed():
    report, tele = _run_with_llm(_Garbage())
    assert report["final_status"] == "ESCALATED_NO_ACTION_PROPOSED"
    assert tele["load_limit"] == 1.0


def test_dangerous_llm_cannot_actuate():
    report, tele = _run_with_llm(_Dangerous())
    assert report["final_status"] == "ESCALATED_NO_ACTION_PROPOSED"
    assert tele["load_limit"] == 1.0
    assert not [e for e in report["events"] if e["event"] == "executed"]


# ------------------------------------------------------------------ contracts & evaluator
def test_contract_rejects_bad_proposals():
    with pytest.raises(ContractError):
        Proposal("FORMAT_DISK").validate()
    with pytest.raises(ContractError):
        Proposal("REDUCE_LOAD", {"load_limit": 1.4}, ExpectedResponse("coolant_c", "decrease")).validate()
    with pytest.raises(ContractError):
        Proposal("REDUCE_LOAD", {"load_limit": 0.6, "pid_kp": 9}, ExpectedResponse("coolant_c", "decrease")).validate()
    with pytest.raises(ContractError):
        Proposal("REDUCE_LOAD", {"load_limit": 0.6}).validate()   # no expected response
    with pytest.raises(ContractError):
        parse_final({"diagnosis": {"primary_hypothesis": "x", "status": "confirmed_diagnosis"}})


def _hist(pre_mean, post_mean, t0=1000.0, window=300.0, noise=0.0):
    import random
    random.seed(0)
    rows = []
    for k in range(int(t0 - 100), int(t0 + window + 1)):
        base = pre_mean if k <= t0 else post_mean
        rows.append({"t": float(k), "coolant_c": base + random.gauss(0, noise), "oil_kpa": 400.0, "trans_c": 60.0,
                     "load_applied": 0.85, "state": "RUNNING"})
    return rows


def test_evaluator_distinguishes_effect_from_noise():
    ev = ResponseEvaluator()
    exp = ExpectedResponse("coolant_c", "decrease", 300.0, 10, safe_limit=98.0)
    good = ev.evaluate(_hist(100, 90), 1000.0, exp, True)
    assert good["verification_status"] == "SUCCESS"
    none = ev.evaluate(_hist(100, 100, noise=0.3), 1000.0, exp, True)
    assert none["verification_status"] == "UNRESOLVED"
    worse = ev.evaluate(_hist(100, 103), 1000.0, exp, True)
    assert worse["verification_status"] == "UNRESOLVED"
    above_safe = ev.evaluate(_hist(110, 105), 1000.0, exp, True)
    assert above_safe["verification_status"] == "UNRESOLVED" and not above_safe["checks"]["below_safe_limit"]
    not_run = ev.evaluate(_hist(100, 90), 1000.0, exp, False)
    assert not_run["execution_status"] == "FAILED"
