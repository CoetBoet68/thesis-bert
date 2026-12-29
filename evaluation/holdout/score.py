"""Reproduce the grouped estimates and paired tests from saved raw predictions."""

import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from cases import HERE, make

REPS = 10000
SEED = 5902
KEYS = ["keyword", "svm", "deployed", "arctic", "lower"]
MAPS = ["deployed", "arctic", "lower", "expected", "absent"]
METRICS = [
    "valid",
    "endpoint",
    "exact",
    "fields",
    "total_fields",
    "bound_endpoint",
    "bound_json",
]
LIMITS = {"macro_f1": 0.9, "endpoint": 0.9, "exact": 0.5, "fields": 0.75}


def read(file):
    return [json.loads(v) for v in file.read_text().splitlines()]


def macro(x):
    return (
        2 * np.diagonal(x, axis1=-1, axis2=-2) / np.maximum(x.sum(-1) + x.sum(-2), 1)
    ).mean(-1)


def weights(rows, stratum, rng):
    assert len(rows) % 4 == 0
    assert all(
        len({x["family"] for x in rows[i : i + 4]}) == 1 for i in range(0, len(rows), 4)
    )
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows[::4]):
        groups[r[stratum]].append(i)
    a = np.zeros((REPS, len(rows) // 4), dtype="float64")
    for indices in groups.values():
        n = len(indices)
        a[:, indices] = rng.multinomial(n, [1 / n] * n, size=REPS)
    return a


def summary(point, b, threshold=None):
    a, z = np.quantile(b, [0.025, 0.975])
    out = dict(estimate=float(point), lower=float(a), upper=float(z))
    if threshold is not None:
        out.update(
            threshold=threshold,
            point_pass=bool(point > threshold),
            lower_above=bool(a > threshold),
        )
    return out


def matrix(rows, intent, k, classes):
    pairs = [
        (classes.index(r["label"]), classes.index(intent[r["id"]][k])) for r in rows
    ]
    z = np.zeros((len(pairs), 6, 6))
    for j, (g, p) in enumerate(pairs):
        z[j, g, p] = 1
    return z.reshape(-1, 4, 6, 6).sum(1)


def classify(rows, intent, rng, classes, out):
    draws = weights(rows, "label", rng)
    arrays = {}
    for k in KEYS:
        x = matrix(rows, intent, k, classes)
        observed = x.sum(0)
        boots = (draws @ x.reshape(len(x), 36)).reshape(-1, 6, 6)
        act = [i for i, t in enumerate(classes) if t.endswith("action")]
        read = [i for i, t in enumerate(classes) if t.endswith("context")]
        estimates = summary(macro(observed), macro(boots), LIMITS["macro_f1"])
        out[k] = dict(
            correct=int(observed.trace()),
            total=len(rows),
            macro_f1=estimates,
            read_as_action=int(observed[read][:, act].sum()),
            action_as_read=int(observed[act][:, read].sum()),
            confusion=observed.astype("int").tolist(),
        )
        arrays[k] = x
    return arrays, draws


def score():
    rows = read(HERE / 'holdout.jsonl')
    assert rows == make()
    predicted = read(HERE / 'predictions/intent.jsonl')
    assert [r["id"] for r in rows] == [r["id"] for r in predicted]
    classes = sorted({r["label"] for r in rows})
    assert len(rows) == 1200 and len(classes) == 6
    intent = {r["id"]:r for r in predicted}
    scores = {}
    classify(rows, intent, np.random.default_rng(SEED), classes, scores)
    assert scores == json.loads((HERE/'classification.json').read_text())
    for arm, result in scores.items():
        f = result['macro_f1']
        print(arm, result['correct'], "of", result['total'],
              "macro F1 %.4f [%.4f, %.4f]" % (f['estimate'], f['lower'], f['upper']))
if __name__ == "__main__":
    score()
