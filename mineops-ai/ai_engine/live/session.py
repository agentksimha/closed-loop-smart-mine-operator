"""Live monitoring session: a streaming loop around the digital twin.

Every tick the twin advances `sim_s_per_tick` simulated seconds (paced to wall-clock if requested), operating
conditions wander randomly (throttle, ambient), a random fault may be injected at a random time, and the
condition monitor looks at the newest data. When an anomaly persists for `persistence` ticks the agent runs a
full investigation through the normal closed loop (diagnose -> C++ decision engine -> execute -> verify),
then monitoring continues.

`LiveMonitorSession.run()` is a generator of plain-dict events so the same loop can feed a terminal or a dashboard:
  {"type": "start" | "tick" | "fault_injected" | "condition_change" | "investigation_started" |
           "investigation_done" | "end", ...}
The "fault_injected" event is scenario ground truth, shown for the human watching; the agent never sees it.
"""
from __future__ import annotations
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from ..agent.engineer import MiningEngineerAgent
from ..agent.llm import ScriptedEngineerLLM
from ..agent.tools import ToolBox
from ..bridge import DEFAULT_BUILD, DecisionClient, TwinClient
from ..feedback.orchestrator import InvestigationOrchestrator, auto_approve
from ..monitoring.detector import ConditionMonitor

FAULT_TYPES = ("cooling_degradation", "lubrication_degradation", "coolant_sensor_drift")
FAULT_CHOICES = ("random", "none") + FAULT_TYPES


@dataclass
class LiveConfig:
    duration_s: float = 1800.0      # simulated seconds to monitor (after warm-up)
    sim_s_per_tick: float = 10.0    # simulated seconds advanced per tick
    tick_real_s: float = 1.0        # wall-clock seconds per tick (0 = run as fast as possible)
    seed: int = 1
    warmup_s: float = 900.0         # reach thermal steady state before monitoring starts
    fault_mode: str = "random"      # random | none | one of FAULT_TYPES
    fault_prob: float = 0.8         # chance that "random" mode injects a fault at all
    persistence: int = 3            # consecutive anomalous ticks before the agent investigates
    cooldown_ticks: int = 12        # ticks to wait after an investigation before the next one
    reinvestigate_after_ticks: int = 60   # an already-investigated anomaly is re-opened only after this long ...
    max_investigations: int = 4           # ... and never more than this many per session
    base_ambient_c: float = 30.0
    base_throttle: float = 0.85
    grade: float = 0.05


class LiveMonitorSession:
    def __init__(self, cfg: LiveConfig, llm=None, retriever=None, approver=auto_approve,
                 build_dir: Path = DEFAULT_BUILD, audit_path: Optional[Path] = None):
        self.cfg, self.llm, self.retriever, self.approver = cfg, llm, retriever, approver
        self.build_dir, self.audit_path = build_dir, audit_path
        self.rng = random.Random(cfg.seed)
        self._stop = False

    def stop(self):
        self._stop = True

    # ------------------------------------------------------------------ operating-condition randomness
    def _wander(self, ambient: float, throttle: float):
        """Slow random walk. Kept gentle on purpose: fast load swings are thermal transients that the model-based
        monitor (steady-state expectation) would otherwise read as faults."""
        c = self.cfg
        ambient = min(max(ambient + self.rng.uniform(-0.15, 0.15), c.base_ambient_c - 4), c.base_ambient_c + 4)
        if self.rng.random() < 0.04:
            throttle = min(max(throttle + self.rng.choice((-1, 1)) * self.rng.uniform(0.01, 0.03),
                               c.base_throttle - 0.08), min(c.base_throttle + 0.08, 0.95))
        return ambient, throttle

    def _plan_fault(self, n_ticks: int) -> Optional[Dict[str, Any]]:
        c = self.cfg
        if c.fault_mode == "none":
            return None
        if c.fault_mode == "random":
            if self.rng.random() > c.fault_prob:
                return None
            ftype = self.rng.choice(FAULT_TYPES)
        elif c.fault_mode in FAULT_TYPES:
            ftype = c.fault_mode
        else:
            raise ValueError(f"unknown fault_mode {c.fault_mode!r}")
        return {"type": ftype, "severity": round(self.rng.uniform(0.35, 0.7), 2), "ramp_s": 120.0,
                "at_tick": self.rng.randint(max(3, n_ticks // 6), max(4, n_ticks // 2))}

    # ------------------------------------------------------------------ main loop
    def run(self) -> Iterator[Dict[str, Any]]:
        c = self.cfg
        n_ticks = int(c.duration_s / c.sim_s_per_tick)
        plan = self._plan_fault(n_ticks)
        ambient, throttle = c.base_ambient_c, c.base_throttle

        with TwinClient(self.build_dir, c.seed) as twin, DecisionClient(self.build_dir, self.audit_path) as decision:
            twin.configure(ambient_c=ambient, grade=c.grade, throttle=throttle)
            twin.step(c.warmup_s)
            monitor = ConditionMonitor(twin, ambient)
            agent = MiningEngineerAgent(self.llm or ScriptedEngineerLLM(), ToolBox(twin, monitor, self.retriever))
            orch = InvestigationOrchestrator(twin, decision, agent, monitor, approver=self.approver)

            yield {"type": "start", "config": c.__dict__.copy(), "n_ticks": n_ticks}
            last_t = twin.telemetry()["now_s"]
            streak, cooldown, n_inv = 0, 0, 0
            handled: Dict[str, int] = {}     # anomaly kind -> tick of the investigation that covered it
            t_wall = time.time()

            def new_rows():
                nonlocal last_t
                span = twin.telemetry()["now_s"] - last_t + 2.0
                rows = [r for r in twin.history(span)["history"] if r["t"] > last_t]
                if rows:
                    last_t = rows[-1]["t"]
                return rows

            for k in range(1, n_ticks + 1):
                if self._stop:
                    break
                prev = (ambient, throttle)
                ambient, throttle = self._wander(ambient, throttle)
                if (ambient, throttle) != prev:
                    twin.configure(ambient_c=ambient, throttle=throttle)
                    monitor.ambient_c = ambient
                if plan and k == plan["at_tick"]:
                    twin.inject_fault(type=plan["type"], severity=plan["severity"], ramp_s=plan["ramp_s"])
                    yield {"type": "fault_injected", "tick": k, "t": last_t, "fault_type": plan["type"], "severity": plan["severity"]}

                twin.step(c.sim_s_per_tick)
                rows = new_rows()
                analysis = monitor.analyse()
                real = [a for a in analysis["anomalies"] if a.kind != "COOLANT_ABSOLUTE_HIGH"]
                # Do not re-open the same problem every few ticks: a kind that was already investigated stays
                # "handled" (escalated / mitigated / recommendation issued) until the re-investigate timer runs out.
                fresh = [a for a in real if a.kind not in handled or k - handled[a.kind] >= c.reinvestigate_after_ticks]
                actionable = bool(fresh) and n_inv < c.max_investigations and cooldown == 0
                streak = streak + 1 if actionable else 0
                cooldown = max(0, cooldown - 1)
                yield {"type": "tick", "tick": k, "n_ticks": n_ticks, "t": last_t, "rows": rows,
                       "ambient_c": ambient, "throttle": throttle, "streak": streak, "cooldown": cooldown,
                       "expected_coolant_c": analysis.get("expected_coolant_c"),
                       "coolant_residual_c": analysis.get("coolant_residual_c"),
                       "oil_residual_frac": analysis.get("oil_residual_frac"),
                       "anomalies": [{"kind": a.kind, "severity": a.severity, "detail": a.detail} for a in analysis["anomalies"]],
                       "handled_kinds": sorted(handled),
                       "note": analysis.get("note")}

                if streak >= c.persistence:
                    n_inv += 1
                    yield {"type": "investigation_started", "tick": k, "t": last_t, "n": n_inv,
                           "kinds": [a.kind for a in real]}
                    report = orch.investigate(monitor.has_anomaly() or analysis)
                    streak, cooldown = 0, c.cooldown_ticks
                    for a in real:
                        handled[a.kind] = k
                    backfill = new_rows()
                    yield {"type": "investigation_done", "tick": k, "t": last_t, "n": n_inv, "report": report, "rows": backfill}

                if c.tick_real_s > 0:                      # keep wall-clock pace
                    delay = c.tick_real_s - (time.time() - t_wall)
                    if delay > 0:
                        time.sleep(delay)
                    t_wall = time.time()

            yield {"type": "end", "ticks_run": k if n_ticks else 0, "investigations": n_inv,
                   "ground_truth": twin.ground_truth(), "final_telemetry": twin.telemetry()["telemetry"]}
