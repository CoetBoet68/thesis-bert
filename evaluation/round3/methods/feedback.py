"""Re-run the KAN-31 policies in isolation and compare with matched random additions."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "evaluation/intent"))
import baselines as b
import numpy as np
import statistics_intent as stats
from prepare import RUN, read_csv, write_csv


def run(folder):
    # The original module writes only into its own RUN. Keep its saved files read-only.
    b.RUN = folder
    (folder / "plan.json").write_bytes((RUN / "plan.json").read_bytes())
    b.main()
    manifest = {}
    for stem in ("dose", "dose_stream", "dose_predictions", "majority_test", "rules_test", "svm_test"):
        name = stem + ".csv"
        raw = (folder / name).read_bytes()
        if raw != (RUN / name).read_bytes():
            raise ValueError(f"Original trial did not reproduce on {name}")
        manifest[name] = dict(sha256=hashlib.sha256(raw).hexdigest(),
                              rows=len(read_csv(folder / name)))
    rows = b.cohort()
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    expected = [r["label"] for r in test]
    random_predictions = []
    scores = read_csv(folder / "dose.csv")
    budget = {(int(r["seed"]), int(r["step"])): int(r["train_n"])
              for r in scores if r["policy"] == "corrections"}
    for seed in b.SEEDS:
        rng = random.Random(93500 + seed)
        seen = set()
        retained = []
        for step, batch in enumerate(b.dose_groups(train, seed), 1):
            incoming = [r for r in batch if r["item"] not in seen]
            seen.update(r["item"] for r in incoming)
            add = budget[seed, step] - len(retained)
            if step == 1 and add != len(incoming):
                raise ValueError("Initial training data do not match")
            # Sample only from the latest batch, before looking at any test output.
            chosen = {r["item"] for r in rng.sample(incoming, add)}
            retained.extend(r for r in incoming if r["item"] in chosen)
            pred = b.predict(b.fit(retained), test)
            if step == 5:
                random_predictions.extend(
                    dict(seed=seed, item=x["item"], predicted=y)
                    for x, y in zip(test, pred, strict=True))
            scores.append(dict(seed=seed, step=step, policy="random", revealed=len(batch),
                               train_n=len(retained), groups=len({r["group"] for r in retained}),
                               accuracy=b.accuracy_score(expected, pred),
                               macro_f1=b.f1_score(expected, pred, labels=b.LABELS,
                                                   average="macro", zero_division=0)))
    write_csv(folder / "policies.csv", scores)
    write_csv(folder / "random_final.csv", random_predictions)
    final = [r for r in read_csv(folder / "dose_predictions.csv")
             if r["step"] == "5" and r["policy"] == "corrections"]
    groups = stats.groups_for(test)
    weights = stats.draws(groups)
    diff, point = [], []
    for seed in b.SEEDS:
        cm, control = [stats.counts(test, [r for r in records if int(r["seed"]) == seed], groups)
                       for records in (final, random_predictions)]
        point.append(stats.metrics(cm.sum(axis=0))["macro_f1"] -
                     stats.metrics(control.sum(axis=0))["macro_f1"])
        diff.append(stats.resample(cm, weights)["macro_f1"] -
                    stats.resample(control, weights)["macro_f1"])
    result = stats.interval(np.mean(point), np.mean(diff, axis=0))
    result = {key: round(value, 10) for key, value in result.items()}
    (folder / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = []
    for policy in ("all", "corrections", "random"):
        for step in range(1, 6):
            sub = [r for r in scores if r["policy"] == policy and int(r["step"]) == step]
            if len(sub) != len(b.SEEDS):
                raise ValueError("Incomplete simulation")
            f1 = [float(r["macro_f1"]) for r in sub]
            summary.append(dict(policy=policy, step=step, n=len(f1),
                                revealed=mean(int(r["revealed"]) for r in sub),
                                retained=mean(int(r["train_n"]) for r in sub),
                                macro_f1=mean(f1), sd=stdev(f1), least=min(f1), most=max(f1)))
    write_csv(folder / "feedback_summary.csv", summary)
    (folder / "replay.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for record in summary:
        if record["step"] in (1, 5):
            print(record)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        run(folder)
        for name in ("policies.csv", "feedback_summary.csv", "replay.json", "random_final.csv", "paired.json"):
            target = HERE / "inputs" / name
            result = (folder / name).read_bytes()
            if sys.argv[1:] == ["--record"] and not target.exists():
                with target.open("xb") as file:
                    file.write(result)
            elif result != target.read_bytes():
                raise SystemExit(f"Changed output in {name}")
