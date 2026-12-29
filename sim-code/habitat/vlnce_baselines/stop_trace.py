"""Offline diagnostics only. Never expose simulator distances to the policy."""
import json
from pathlib import Path


class StopTrace:
    def __init__(self, folder, episode):
        root = Path(folder) / "stop_trace"
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"{episode}.jsonl"
        self.distance = None
        self.attempt = 0

    def observe(self, info, step, action):
        values = info.get("position", {}).get("distance", [])
        d = values[-1] if len(values) else info.get("distance_to_goal")
        self.distance = float(d) if d is not None else None
        self.event("motion", step, action=int(action))

    def event(self, kind, step, **fields):
        if kind == "verify":
            self.attempt += 1
        row = dict(event=kind, step=int(step), distance=self.distance,
                   attempt=self.attempt, **fields)
        with self.path.open("a") as f:
            print(json.dumps(row), file=f)
