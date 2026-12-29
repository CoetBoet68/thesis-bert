"""Verify the stored study data and repeat the calculations from individual records."""

import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if not __debug__:
    sys.exit("Run without -O so the checks are active.")
if sys.version_info < (3, 12):
    sys.exit("Use Python 3.12 or newer.")


def lines(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return [json.loads(row) for row in f]


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run(name, *args, expected=None):
    cmd = [sys.executable, "-B", HERE / name, *args]
    print("Checking", name, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    for option in ("KAN43_EVIDENCE", "KAN43_RUN", "INTENT_RUN", "NOTES_RUN", "ANSWER_WORK", "PYTHONPATH"):
        env.pop(option, None)
    if expected is None:
        subprocess.run(cmd, check=True, env=env, cwd=HERE)
        return
    data = subprocess.check_output(cmd, env=env, cwd=HERE)
    reference = (HERE / expected).read_bytes()
    if expected.endswith(".json"):
        assert json.loads(data) == json.loads(reference), name
    else:
        assert data == reference, name


for row in (HERE / "SHA256SUMS").read_text().splitlines():
    digest, filename = row.split("  ", 1)
    target = HERE / filename
    assert target.resolve().is_relative_to(HERE) and not target.is_symlink()
    with target.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch: {filename}")
print("Checksums verified.", flush=True)

run("holdout/score.py")
run("round4/intent/report.py", expected="round4/intent/evidence/results.json")
run("round4/intent/secondary.py", expected="round4/intent/evidence/second/results.json")
run("round3/methods/feedback.py")
cases = table("round4/intent/evidence/second/release.csv")
pred = {r["item"]:r["predicted"] for r in table("intent/evidence/balanced.csv")}
pairs = [(r["label"], pred[r["item"]]) for r in cases]
assert len(cases) == len(pred) == 384
f1 = statistics.mean(
    2 * sum(x == y == c for x, y in pairs)
    / sum((x == c) + (y == c) for x, y in pairs)
    for c in set(x for x, y in pairs)
)
assert round(f1, 3) == 0.916 and sum(a == b for a,b in pairs) == 352
print(f"Table 24: 352/384, macro F1 {f1:.3f}. Training and feedback comparisons verified.")

print("All checks passed.")
