"""Thin JSON-lines clients for the two C++ processes (twin + low-level controller, decision engine).

The C++ side is the source of truth; these classes only serialise requests and parse replies.
For production, replace with gRPC/Protobuf per the spec - the message shapes stay the same.
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BUILD = REPO / "cpp" / "build"
MACHINE_ID = "HAUL_TRUCK_001"


def find_exe(build_dir: Path, name: str) -> Path:
    """Locate a built C++ executable: plain name (Linux/macOS/MinGW), .exe (Windows), or MSVC's Release/Debug subfolder."""
    for sub in ("", "Release", "Debug"):
        for ext in ("", ".exe"):
            cand = Path(build_dir) / sub / f"{name}{ext}"
            if cand.is_file():
                return cand
    return Path(build_dir) / name   # not found; _JsonLineProcess raises a clear error naming this path


def binaries_present(build_dir: Path = DEFAULT_BUILD) -> bool:
    return find_exe(build_dir, "twin_cli").is_file() and find_exe(build_dir, "decision_cli").is_file()


class _JsonLineProcess:
    def __init__(self, argv: List[str]):
        if not Path(argv[0]).is_file():
            raise FileNotFoundError(
                f"C++ executable not found: {argv[0]}\n"
                "Build it first:  cmake -S cpp -B cpp/build  &&  cmake --build cpp/build --config Release")
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, bufsize=1)

    def call(self, **msg) -> Dict[str, Any]:
        if self.proc.poll() is not None:
            raise RuntimeError(f"C++ process exited: {self.proc.stderr.read()}")
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        return reply

    def close(self):
        try:
            if self.proc.poll() is None:
                self.call(cmd="quit")
                self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class TwinClient(_JsonLineProcess):
    def __init__(self, build_dir: Path = DEFAULT_BUILD, seed: int = 1):
        super().__init__([str(find_exe(build_dir, "twin_cli")), "--seed", str(seed)])

    def _ok(self, r):
        if not r.get("ok"):
            raise RuntimeError(f"twin error: {r.get('error')}")
        return r

    def configure(self, **kw): return self._ok(self.call(cmd="configure", **kw))
    def step(self, seconds: float): return self._ok(self.call(cmd="step", seconds=seconds))
    def telemetry(self): return self._ok(self.call(cmd="telemetry"))
    def history(self, last_s: float = 600.0): return self._ok(self.call(cmd="history", last_s=last_s))
    def inject_fault(self, type: str, severity: float = 0.3, onset_s: float = 0.0, ramp_s: float = 60.0):
        return self._ok(self.call(cmd="inject_fault", type=type, severity=severity, onset_s=onset_s, ramp_s=ramp_s))
    def clear_faults(self): return self._ok(self.call(cmd="clear_faults"))
    def set_load_limit(self, v: float): return self._ok(self.call(cmd="set_load_limit", value=v))
    def reset_trip(self): return self._ok(self.call(cmd="reset_trip"))
    def sensor_dropout(self, on: bool): return self._ok(self.call(cmd="sensor_dropout", on=on))
    def nominal_model(self, load: float, ambient_c: Optional[float] = None):
        kw = {"load": load}
        if ambient_c is not None:
            kw["ambient_c"] = ambient_c
        return self._ok(self.call(cmd="nominal_model", **kw))
    def ground_truth(self): return self._ok(self.call(cmd="ground_truth"))   # evaluation only

    def snapshot(self) -> Dict[str, Any]:
        """Machine snapshot in the shape the decision engine expects."""
        r = self.telemetry()
        t = r["telemetry"]
        return {"machine_id": MACHINE_ID, "now_s": r["now_s"], "telemetry_t": t["t"],
                "sensors_valid": t["valid"], "state": t["state"], "load_limit": t["load_limit"],
                "coolant_c": t["coolant_c"], "oil_kpa": t["oil_kpa"]}


class DecisionClient(_JsonLineProcess):
    def __init__(self, build_dir: Path = DEFAULT_BUILD, audit_path: Optional[Path] = None):
        argv = [str(find_exe(build_dir, "decision_cli"))]
        if audit_path:
            argv += ["--audit", str(audit_path)]
        super().__init__(argv)

    def validate(self, proposal: Dict[str, Any], snapshot: Dict[str, Any]):
        return self.call(cmd="validate", proposal=proposal, snapshot=snapshot)
    def human_decision(self, action_id: str, approved: bool): return self.call(cmd="human_decision", action_id=action_id, approved=approved)
    def mark_executing(self, action_id: str): return self.call(cmd="mark_executing", action_id=action_id)
    def mark_executed(self, action_id: str, ok: bool = True): return self.call(cmd="mark_executed", action_id=action_id, ok=ok)
    def mark_verifying(self, action_id: str): return self.call(cmd="mark_verifying", action_id=action_id)
    def report_outcome(self, action_id: str, resolved: bool): return self.call(cmd="report_outcome", action_id=action_id, resolved=resolved)
    def status(self, action_id: str): return self.call(cmd="status", action_id=action_id)
