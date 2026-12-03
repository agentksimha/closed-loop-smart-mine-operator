"""Typed contracts between the agent and the rest of the system.

The agent can only ever produce a `Proposal`. It never creates action ids (the orchestrator does,
so ids are unique and replay-safe), and parameters are bounded here *and* re-validated in C++.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

ALLOWED_ACTIONS = {
    "CREATE_ALERT": {},
    "GENERATE_REPORT": {},
    "RECOMMEND_INSPECTION": {},
    "REDUCE_LOAD": {"load_limit": (0.0, 1.0)},
    "INITIATE_SIMULATED_SHUTDOWN": {},
}
ALLOWED_VARIABLES = {"coolant_c", "oil_kpa", "trans_c", "load_applied"}
ALLOWED_DIRECTIONS = {"decrease", "increase", "stable"}


class ContractError(ValueError):
    pass


@dataclass
class ExpectedResponse:
    variable: str
    direction: str
    evaluation_window_seconds: float = 300.0
    minimum_observation_count: int = 10
    safe_limit: Optional[float] = None     # variable must also end below this (e.g. coolant warn level)

    def validate(self):
        if self.variable not in ALLOWED_VARIABLES:
            raise ContractError(f"unknown variable {self.variable!r}")
        if self.direction not in ALLOWED_DIRECTIONS:
            raise ContractError(f"bad direction {self.direction!r}")
        if not (60.0 <= self.evaluation_window_seconds <= 1800.0):
            raise ContractError("evaluation window must be 60-1800 s")
        if not (5 <= self.minimum_observation_count <= 600):
            raise ContractError("minimum_observation_count out of range")


@dataclass
class Proposal:
    action_type: str
    params: Dict[str, float] = field(default_factory=dict)
    expected_response: Optional[ExpectedResponse] = None
    rationale: str = ""

    def validate(self):
        if self.action_type not in ALLOWED_ACTIONS:
            raise ContractError(f"action_type {self.action_type!r} not allowed")
        schema = ALLOWED_ACTIONS[self.action_type]
        for k, v in self.params.items():
            if k not in schema:
                raise ContractError(f"parameter {k!r} not allowed for {self.action_type}")
            lo, hi = schema[k]
            if not isinstance(v, (int, float)) or not (lo <= float(v) <= hi):
                raise ContractError(f"parameter {k}={v!r} outside [{lo},{hi}]")
        for k in schema:
            if k not in self.params:
                raise ContractError(f"{self.action_type} requires parameter {k!r}")
        if self.action_type in ("REDUCE_LOAD", "INITIATE_SIMULATED_SHUTDOWN") and self.expected_response is None:
            raise ContractError("operational actions must state an expected_response")
        if self.expected_response:
            self.expected_response.validate()


@dataclass
class Diagnosis:
    primary_hypothesis: str
    alternative_hypotheses: List[str] = field(default_factory=list)
    confidence: float = 0.0            # model estimate, NOT a calibrated probability
    evidence: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    status: str = "possible_fault"     # detected_anomaly | possible_fault | confirmed_diagnosis

    def validate(self):
        if not (0.0 <= self.confidence <= 1.0):
            raise ContractError("confidence must be in [0,1]")
        if self.status not in ("detected_anomaly", "possible_fault", "confirmed_diagnosis"):
            raise ContractError("bad diagnosis status")
        if self.status == "confirmed_diagnosis":
            # the agent proposes investigations; it does not certify faults
            raise ContractError("agent may not issue a confirmed diagnosis")


@dataclass
class InvestigationResult:
    diagnosis: Diagnosis
    proposal: Optional[Proposal]
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def parse_final(obj: Dict[str, Any]) -> InvestigationResult:
    """Build + validate an InvestigationResult from the LLM's final JSON. Raises ContractError."""
    try:
        d = obj["diagnosis"]
        diag = Diagnosis(primary_hypothesis=str(d["primary_hypothesis"]),
                         alternative_hypotheses=[str(x) for x in d.get("alternative_hypotheses", [])],
                         confidence=float(d.get("confidence", 0.0)),
                         evidence=[str(x) for x in d.get("evidence", [])],
                         citations=[str(x) for x in d.get("citations", [])],
                         status=str(d.get("status", "possible_fault")))
        diag.validate()
        prop = None
        pa = obj.get("proposed_action")
        if pa:
            er = pa.get("expected_response")
            exp = ExpectedResponse(**er) if er else None
            prop = Proposal(action_type=str(pa["action_type"]), params={k: float(v) for k, v in pa.get("params", {}).items()},
                            expected_response=exp, rationale=str(pa.get("rationale", "")))
            prop.validate()
        return InvestigationResult(diag, prop)
    except ContractError:
        raise
    except (KeyError, TypeError, ValueError) as e:
        raise ContractError(f"malformed final output: {e}") from e
