"""Verify downloaded PTB-XL files against PhysioNet's SHA256SUMS.txt."""
from __future__ import annotations

import hashlib
from pathlib import Path


def verify_sha256(raw_dir: str | Path, prefixes=("records100/", "ptbxl_database.csv",
                                                  "scp_statements.csv")) -> dict:
    raw_dir = Path(raw_dir)
    expected = {}
    for line in (raw_dir / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        if name.startswith(prefixes):
            expected[name] = h
    missing, mismatched = [], []
    for name, h in expected.items():
        p = raw_dir / name
        if not p.exists():
            missing.append(name)
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            mismatched.append(name)
    return {"n_expected": len(expected), "n_missing": len(missing),
            "n_mismatched": len(mismatched), "missing": missing[:20],
            "mismatched": mismatched[:20]}
