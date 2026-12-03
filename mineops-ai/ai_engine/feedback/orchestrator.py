"""Investigation orchestrator: runs the bounded closed loop

 anomaly -> diagnose -> propose -> C++ validation -> (human approval) -> execute -> observe ->
 evaluate -> resolved | re-diagnose (bounded) | escalate

It owns action ids and the event history (append-only). The agent never touches the twin."""
from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..agent.contracts import Proposal
from ..agent.engineer import MiningEngineerAgent
from ..bridge import MACHINE_ID, DecisionClient, TwinClient
from ..monitoring.detector import ConditionMonitor
from .evaluator import ResponseEvaluator

Approver = Callable[[Dict[str, Any], Dict[str, Any]], bool]


def auto_approve(_proposal, _decision) -> bool:
    """SIMULATED human operator that approves everything. For demos/tests only."""
    return True


class InvestigationOrchestrator:
    def __init__(self, twin: TwinClient, decision: DecisionClient, agent: MiningEngineerAgent,
                 monitor: ConditionMonitor, approver: Approver = auto_approve, evaluator: Optional[ResponseEvaluator] = None,
                 max_diagnosis_attempts: int = 3, max_duration_s: float = 3600.0, report_dir: Optional[Path] = None):
        self.twin, self.decision, self.agent, self.monitor = twin, decision, agent, monitor
        self.approver, self.evaluator = approver, evaluator or ResponseEvaluator()
        self.max_attempts, self.max_duration_s = max_diagnosis_attempts, max_duration_s
        self.report_dir = report_dir
        self._inv_counter = 0

    # ------------------------------------------------------------------ monitoring
    def monitor_until_anomaly(self, max_s: float = 3600.0, poll_s: float = 10.0, persistence: int = 3):
        elapsed, streak, last = 0.0, 0, None
        while elapsed < max_s:
            self.twin.step(poll_s)
            elapsed += poll_s
            a = self.monitor.has_anomaly()
            streak = streak + 1 if a else 0
            last = a or last
            if streak >= persistence:
                return last
        return None

    # ------------------------------------------------------------------ investigation
    def investigate(self, anomaly: Dict[str, Any]) -> Dict[str, Any]:
        self._inv_counter += 1
        inv_id = f"INV_{self._inv_counter:03d}"
        events: List[Dict[str, Any]] = []
        t_start = self.twin.telemetry()["now_s"]

        def log(kind: str, **data):
            events.append({"t": self.twin.telemetry()["now_s"], "event": kind, **data})

        kinds = [x.kind for x in anomaly["anomalies"]]
        log("anomaly_detected", kinds=kinds, residual_c=anomaly.get("coolant_residual_c"))
        previous: List[Dict[str, Any]] = []
        final = "ESCALATED_RETRY_LIMIT"

        for attempt in range(1, self.max_attempts + 1):
            if self.twin.telemetry()["now_s"] - t_start > self.max_duration_s:
                final = "ESCALATED_MAX_DURATION"
                break
            ctx = {"machine_id": MACHINE_ID, "investigation_id": inv_id, "attempt": attempt,
                   "anomaly_kinds": kinds, "previous_actions": previous}
            result = self.agent.investigate(ctx)
            log("diagnosis", attempt=attempt, diagnosis=asdict(result.diagnosis), tools_used=[c["tool"] for c in result.tool_calls])
            prop: Optional[Proposal] = result.proposal
            if prop is None:
                final = "ESCALATED_NO_ACTION_PROPOSED"
                break

            action_id = f"ACT_{inv_id}_{attempt}"
            pdict = {"action_id": action_id, "investigation_id": inv_id, "machine_id": MACHINE_ID,
                     "action_type": prop.action_type, "params": prop.params}
            snap = self.twin.snapshot()
            dec = self.decision.validate(pdict, snap)
            log("decision", action_id=action_id, action_type=prop.action_type, params=prop.params,
                decision=dec.get("decision"), reasons=dec.get("reasons"), rule_trace=dec.get("rule_trace"))
            if not dec.get("ok") or dec["decision"] == "REJECTED":
                final = "ESCALATED_ATTEMPT_BUDGET" if dec.get("escalate") else "ESCALATED_PROPOSAL_REJECTED"
                break
            if dec["decision"] == "HUMAN_APPROVAL_REQUIRED":
                approved = bool(self.approver(pdict, dec))
                self.decision.human_decision(action_id, approved)
                log("human_decision", action_id=action_id, approved=approved)
                if not approved:
                    final = "DENIED_BY_HUMAN"
                    break

            if dec["action_class"] in ("INFORMATIONAL", "ADVISORY"):
                log("recommendation_recorded", action_id=action_id, action_type=prop.action_type, rationale=prop.rationale)
                final = "RECOMMENDATION_ISSUED"
                break

            # ---- operational: execute through the low-level controller, observe, verify
            self.decision.mark_executing(action_id)
            t0 = self.twin.telemetry()["now_s"]
            ok = self._execute(prop)
            self.decision.mark_executed(action_id, ok)
            log("executed", action_id=action_id, ok=ok)
            self.decision.mark_verifying(action_id)
            window = prop.expected_response.evaluation_window_seconds
            self.twin.step(window)
            hist = self.twin.history(window + 150.0)["history"]
            ev = self.evaluator.evaluate(hist, t0, prop.expected_response, ok)
            self.decision.report_outcome(action_id, ev["verification_status"] == "SUCCESS")
            log("verification", action_id=action_id, **ev)
            previous.append({"action_type": prop.action_type, "params": prop.params,
                             "verification": ev["verification_status"], "observations": ev.get("observations"),
                             "reason": ev["reason"]})
            if ev["verification_status"] == "SUCCESS":
                final = "MITIGATED_PENDING_INSPECTION"
                self._follow_up_inspection(inv_id, attempt, log)
                break
            # unresolved -> loop: bounded re-diagnosis with the failure in context

        log("investigation_closed", status=final)
        report = {"investigation_id": inv_id, "final_status": final, "events": events}
        if self.report_dir:
            self.report_dir.mkdir(parents=True, exist_ok=True)
            (self.report_dir / f"{inv_id}.json").write_text(json.dumps(report, indent=2))
        return report

    # ------------------------------------------------------------------ helpers
    def _execute(self, prop: Proposal) -> bool:
        if prop.action_type == "REDUCE_LOAD":
            r = self.twin.set_load_limit(prop.params["load_limit"])
            return bool(r.get("ok"))
        if prop.action_type == "INITIATE_SIMULATED_SHUTDOWN":
            return bool(self.twin.configure(throttle=0.0).get("ok"))   # simulated stop: zero demand
        return False

    def _follow_up_inspection(self, inv_id: str, attempt: int, log):
        """A mitigation is not a repair: always file an inspection recommendation through the engine."""
        aid = f"ACT_{inv_id}_{attempt}_INSPECT"
        pd = {"action_id": aid, "investigation_id": inv_id, "machine_id": MACHINE_ID,
              "action_type": "RECOMMEND_INSPECTION", "params": {}}
        d = self.decision.validate(pd, self.twin.snapshot())
        log("follow_up_inspection", action_id=aid, decision=d.get("decision"))
