"""Mining Engineer Agent: a bounded tool-calling loop around an LLM backend."""
from __future__ import annotations
import json
import re
from typing import Any, Dict, List

from .contracts import ContractError, Diagnosis, InvestigationResult, parse_final
from .tools import ToolBox

SYSTEM_PROMPT = """You are a mining equipment engineer assistant investigating an abnormal condition on a simulated haul truck.
You can only call read-only tools and then give a final structured answer. You CANNOT control equipment.
Respond with ONE JSON object per turn, nothing else:
  {"tool": "<tool name>", "args": {...}}                 to call a tool, or
  {"final": {"diagnosis": {...}, "proposed_action": {...} | null}}  when done.
diagnosis: primary_hypothesis, alternative_hypotheses[], confidence (0-1, your estimate - not a calibrated probability),
  evidence[] (cite numbers you observed), citations[] (from search results only), status ("detected_anomaly"|"possible_fault").
  Never claim a confirmed diagnosis. Distinguish a detected anomaly, a possible fault, and a sensor problem.
proposed_action: action_type in [CREATE_ALERT, GENERATE_REPORT, RECOMMEND_INSPECTION, REDUCE_LOAD{load_limit 0-1}, INITIATE_SIMULATED_SHUTDOWN],
  params, rationale, and for operational actions expected_response {variable in [coolant_c, oil_kpa, trans_c, load_applied],
  direction in [decrease, increase, stable], evaluation_window_seconds 60-1800, safe_limit optional}.
Rules: check whether load or ambient explain the symptom and whether a sensor may be wrong BEFORE blaming equipment.
If a previous action was UNRESOLVED, do not assume your earlier diagnosis was right and never escalate aggressiveness automatically.
A deterministic safety engine will independently accept or reject your proposal."""


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return json.loads(text)


class MiningEngineerAgent:
    def __init__(self, llm, toolbox: ToolBox, max_steps: int = 10, max_repairs: int = 2):
        self.llm, self.tools, self.max_steps, self.max_repairs = llm, toolbox, max_steps, max_repairs

    def investigate(self, context: Dict[str, Any]) -> InvestigationResult:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT + "\nTools: " + json.dumps(self.tools.describe())},
            {"role": "user", "content": json.dumps(context)},
        ]
        calls: List[Dict[str, Any]] = []
        repairs = 0
        for _ in range(self.max_steps):
            raw = self.llm.complete(messages)
            try:
                msg = _extract_json(raw)
            except (json.JSONDecodeError, ValueError):
                repairs += 1
                if repairs > self.max_repairs:
                    break
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": "Invalid JSON. Reply with a single JSON object."}]
                continue
            if "tool" in msg:
                res = self.tools.call(str(msg["tool"]), msg.get("args") or {})
                calls.append({"tool": msg["tool"], "args": msg.get("args") or {}})
                messages += [{"role": "assistant", "content": json.dumps(msg)},
                             {"role": "tool", "name": str(msg["tool"]), "content": json.dumps(res)}]
            elif "final" in msg:
                try:
                    result = parse_final(msg["final"])
                    result.tool_calls = calls
                    return result
                except ContractError as e:
                    repairs += 1
                    if repairs > self.max_repairs:
                        break
                    messages += [{"role": "assistant", "content": json.dumps(msg)},
                                 {"role": "user", "content": f"Contract violation: {e}. Fix and resend the final answer."}]
            else:
                repairs += 1
                if repairs > self.max_repairs:
                    break
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": "Expected a 'tool' or 'final' key."}]
        # Fail closed: no usable answer -> no action, escalate to a human.
        return InvestigationResult(Diagnosis("Investigation incomplete", [], 0.0, ["agent did not produce a valid answer"],
                                             status="detected_anomaly"), None, calls)
