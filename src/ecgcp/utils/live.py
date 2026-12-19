"""Live run logging for the dashboard.

Each run writes to results/runs/live/<run_id>/:
  status.json   current state (overwritten atomically)
  events.jsonl  append-only stream of step / epoch / final events
  config.json   the run's config
The dashboard server (app/dashboard/server.py) only reads these files, so training never
depends on the UI being open.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ecgcp.utils.common import resolve

LIVE_DIR = "results/runs/live"


class LiveLogger:
    def __init__(self, run_id: str, model: str, config: dict, meta: dict | None = None):
        self.dir = resolve(LIVE_DIR) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = open(self.dir / "events.jsonl", "a", buffering=1)
        self.status = {"run_id": run_id, "model": model, "state": "starting",
                       "started": time.time(), "updated": time.time(), **(meta or {})}
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self._write_status()

    def _write_status(self):
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(self.status, default=float))
        os.replace(tmp, self.dir / "status.json")

    def update(self, **kw):
        self.status.update(kw, updated=time.time())
        self._write_status()

    def event(self, kind: str, **kw):
        self.events.write(json.dumps({"type": kind, "t": time.time(), **kw}, default=float) + "\n")

    def close(self, state: str = "finished", **kw):
        self.update(state=state, **kw)
        self.events.close()
