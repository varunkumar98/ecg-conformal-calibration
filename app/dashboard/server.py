"""ECG model dashboard: results explorer + real-time training monitor.

Serves a single-page UI. Updates are pushed with Server-Sent Events (/api/stream) as soon
as any run log or results table changes on disk; /api/state is the same payload on demand.
The state is assembled only from files the experiments already write:
  results/runs/live/<run_id>/{status.json,events.jsonl}   live and past runs
  results/tables/*.csv, results/predictions/*_test.csv     analysis views (/api/results)

Usage:
  uv run python app/dashboard/server.py                 # http://127.0.0.1:8765
  uv run python app/dashboard/server.py --export results/dashboard   # static snapshot
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
CASES = ROOT / "data/processed/demo/explorer"          # Case explorer data (scripts/93_explorer_data.py)
TABLES = ROOT / "results" / "tables"
LIVE = ROOT / "results" / "runs" / "live"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
ACTIVE = {"starting", "running", "evaluating"}
MAX_STEP_POINTS = 1200
STALL_S = 300


def _read_events(path: Path):
    steps, epochs, final, early = [], [], None, None
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue                      # partially written last line
                t = e.get("type")
                if t == "step":
                    steps.append([e["global_step"], e["loss"]])
                elif t == "epoch":
                    epochs.append({k: v for k, v in e.items() if k not in ("type", "t")})
                elif t == "final":
                    final = e
                elif t == "early_stop":
                    early = e
    if len(steps) > MAX_STEP_POINTS:
        k = len(steps) // MAX_STEP_POINTS + 1
        steps = steps[::k] + [steps[-1]]
    return steps, epochs, final, early


def _status(d: Path):
    try:
        s = json.loads((d / "status.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if s.get("state") in ACTIVE and time.time() - s.get("updated", 0) > STALL_S:
        s["state"] = "stalled"
    return s


def run_summaries():
    out = []
    if LIVE.exists():
        for d in LIVE.iterdir():
            s = _status(d)
            if s:
                out.append({k: s.get(k) for k in (
                    "run_id", "model", "state", "started", "updated", "epoch", "max_epochs",
                    "best_epoch", "best_dev_auroc", "test_auroc_macro", "train_s")})
    out.sort(key=lambda r: r.get("started") or 0, reverse=True)
    return out


def run_detail(run_id: str | None, summaries):
    if not summaries:
        return None
    if run_id is None or not any(r["run_id"] == run_id for r in summaries):
        active = [r for r in summaries if r["state"] in ACTIVE]
        run_id = (active or summaries)[0]["run_id"]
    d = LIVE / run_id
    steps, epochs, final, early = _read_events(d / "events.jsonl")
    return {"status": _status(d), "steps": steps, "epochs": epochs, "final": final,
            "early_stop": early}


def leaderboard():
    rows = []
    for p in sorted(TABLES.glob("phase*_metrics.csv")):
        df = pd.read_csv(p, index_col="metric")
        rows.append({"model": str(df["model"].iloc[0]),
                     "metrics": {k: [float(r.estimate), float(r.ci_low), float(r.ci_high)]
                                 for k, r in df.iterrows()}})
    return rows


def state(run_id: str | None = None):
    summaries = run_summaries()
    return {"generated": time.time(), "classes": CLASSES, "runs": summaries,
            "run": run_detail(run_id, summaries), "leaderboard": leaderboard()}


def signature() -> tuple:
    """Cheap change detector: mtimes and sizes of every file the state depends on."""
    files = list(TABLES.glob("phase*_metrics.csv"))
    if LIVE.exists():
        for d in LIVE.iterdir():
            files += [d / "status.json", d / "events.jsonl"]
    sig = []
    for f in files:
        try:
            st = f.stat()
            sig.append((str(f), st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            pass
    return tuple(sorted(sig))


_RES = {"sig": None, "body": None}


def results_body() -> bytes:
    """Analysis payload, rebuilt only when a results table or saved prediction changes."""
    sig = R.signature()
    if sig != _RES["sig"]:
        _RES["body"] = json.dumps(R.build(), default=float).encode()
        _RES["sig"] = sig
    return _RES["body"]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def log_message(self, *a):
        pass

    def send_head(self):
        # static assets: always revalidate, so an edited app.js / style.css is never served stale
        self._static = True
        return super().send_head()

    def end_headers(self):
        if getattr(self, "_static", False):
            self.send_header("Cache-Control", "no-cache")
            self._static = False
        super().end_headers()

    def _json(self, obj):
        body = json.dumps(obj, default=float).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        run = parse_qs(url.query).get("run", [None])[0]
        if url.path == "/api/state":
            return self._json(state(run))
        if url.path == "/api/results":
            body = results_body()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if url.path.startswith("/cases/"):
            f = (CASES / url.path[len("/cases/"):]).resolve()
            if not f.is_relative_to(CASES.resolve()) or not f.is_file():
                return self.send_error(404)
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if f.suffix == ".json" else "application/octet-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if url.path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last, last_sent = None, 0.0
            try:
                while True:
                    sig = signature()
                    now = time.time()
                    if sig != last:
                        payload = json.dumps(state(run), default=float)
                        self.wfile.write(f"data: {payload}\n\n".encode())
                        self.wfile.flush()
                        last, last_sent = sig, now
                    elif now - last_sent > 15:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        last_sent = now
                    time.sleep(0.5)
            except (BrokenPipeError, ConnectionResetError):
                return
        return super().do_GET()


def export(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    for f in STATIC.iterdir():
        shutil.copy(f, outdir / f.name)
    snap = state()
    snap["details"] = {r["run_id"]: run_detail(r["run_id"], snap["runs"]) for r in snap["runs"]}
    (outdir / "state.json").write_text(json.dumps(snap, default=float))
    (outdir / "results.json").write_bytes(results_body())
    if CASES.exists():
        shutil.copytree(CASES, outdir / "cases", dirs_exist_ok=True)
    print(f"static snapshot written to {outdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--export", type=Path, default=None)
    a = ap.parse_args()
    if a.export:
        export(a.export if a.export.is_absolute() else ROOT / a.export)
        return
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"monitor on http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
