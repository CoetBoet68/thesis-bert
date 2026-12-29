"""Inputs for the scoped offline study. No API calls or credentials."""
import os
import random
import sys
import hashlib
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "intent"))
from prepare import RUN as PREVIOUS, ROOT, LABELS, normalise, read_csv, filehash, write_csv, write_json, now
from protocol import PLAN

PRIVATE = Path(os.environ.get("KAN43_RUN", ROOT / ".local/research/runs/round4/intent")).resolve()
EVIDENCE = HERE / "evidence"
SIZES = (0, 1000, 5000, 10000, 15000, 30000)
SEEDS = (42, 17, 71, 91, 137)
HOLDOUT = (
    ("BAY-715", "archive migration", "Morgan", 287, "opal/barge", "these checks are useful", "next Tuesday", "08:40", "10:20"),
    ("MST-619", "delivery receipts", "Tamsin", 367, "brook/zephyr", "we should try this again", "this Friday", "11:30", "12:45"),
    ("YES-982", "service credits", "Irina", 932, "coast/orbit", "it looks good on my side", "Wednesday", "14:00", "16:10"),
    ("POD-553", "mobile signup", "Rocco", 646, "prism/echo", "this needs another restart", "next Monday", "16:20", "17:45"),
)
FIELDS = "key topic person num repo msg day start end".split()


def forms(path):
    templates = {}
    for line in (HERE / path).read_text().splitlines():
        if line.startswith("["):
            name = line[1:-1]
            assert name in LABELS and name not in templates
            templates[name] = []
        elif line:
            templates[name].append(line)
    assert list(templates) == LABELS
    return templates


def challenge():
    for key, group in forms("challenge.txt").items():
        assert len(group) == 24, (key, len(group))
        for i, template in enumerate(group):
            for j, slots in enumerate(HOLDOUT):
                fields = dict(zip(FIELDS, slots, strict=True))
                stem = f'c{LABELS.index(key)}-{i+1:02}'
                yield dict(item=f"{stem}-{j}", group=stem, label=key,
                           section="mixed" if i >= 18 else "ordinary", text=template.format(**fields))


def previous():
    path = PREVIOUS / "split.csv"
    assert filehash(path) == PLAN["frozen_split"]
    rows = read_csv(path)
    return {f:[x for x in rows if x["split"] == f] for f in ["train", "validation", "test"]}


def distinct(rows):
    assert len({x["item"] for x in rows}) == len(rows)
    assert len({normalise(x["text"]) for x in rows}) == len(rows)


def lock_challenge():
    PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    path = PRIVATE / "challenge.csv"
    assert not path.exists()
    rows = list(challenge())
    distinct(rows + sum(previous().values(), []))
    write_csv(path, rows)
    manifest = dict(recorded=now(), count=len(rows), challenge_sha256=filehash(path),
                    original_sha256=PLAN["frozen_split"], protocol_sha256=filehash(HERE / "protocol.md"),
                    templates_sha256=filehash(HERE / "challenge.txt"))
    write_json(PRIVATE / "challenge.json", manifest)
    print(manifest)


if __name__ == "__main__":
    lock_challenge()
