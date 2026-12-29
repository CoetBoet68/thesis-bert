"""Recompute held-out and regression metrics from recorded, ID-aligned classifier output."""
from collections import Counter
import csv
import json
import hashlib
from pathlib import Path
import os
import shutil
import sys
import time

from data import HERE, PRIVATE, PREVIOUS, EVIDENCE, LABELS, SIZES, SEEDS, previous, challenge, read_csv, write_csv, write_json, filehash, forms, normalise
from augment import inputs, signature
from statistics_intent import groups_for, draws, counts, metrics, K, paired, resample, interval
import numpy as np
from sklearn.metrics import f1_score

OUT = Path(os.environ.get("KAN43_EVIDENCE", EVIDENCE))
NEURAL = ("fresh", "deployed", "augmented")
WIDTHS = (12,36,72,108,144,180)


def export():
    assert not OUT.exists()
    folds, added, cases = inputs()
    assert cases == list(challenge())
    src = PRIVATE / "neural"
    OUT.mkdir(parents=True)
    for name in ("freeze.json","challenge.csv","controls/control_predictions.csv",
                 "controls/control_details.csv","controls/metadata.json","neural/inference.json",
                 "neural/fresh.json","neural/fresh_curve.csv","neural/fresh_batches.csv"):
        shutil.copyfile(PRIVATE / name, OUT / Path(name).name)
    write_csv(OUT / "exposed.csv", [{k:r[k] for k in ("item","group","label")} for r in folds["test"]])
    for name in NEURAL:
        shutil.copyfile(src / (name+"_challenge.csv"), OUT / (name+"_challenge.csv"))
        p = src / "fresh_test.csv" if name == "augmented" else PREVIOUS / (name+"_test.csv")
        shutil.copyfile(p, OUT / (name+"_test.csv"))
    write_json(OUT / "overlap.json", overlap(folds, added, cases))


def overlap(folds, added, cases, extra=("training.txt",), test="challenge.txt"):
    result = {}
    seen = {normalise(r["text"]) for r in cases}
    masks = [signature(f) for group in forms(test).values() for f in group]
    tools = [signature(f) for file in extra for group in forms(file).values() for f in group]
    same = [max(len(x & y) / max(1,len(x | y)) for y in tools) for x in masks]
    result["masked_forms"] = dict(n=len(same), above_80=sum(s >= .8 for s in same),
                                  largest_round4_jaccard=max(same))
    for key,rows in [*folds.items(), ("added", added)]:
        exact = [r for r in rows if normalise(r["text"]) in seen]
        assert not exact
        index = {}
        for j,r in enumerate(rows):
            sig = signature(r["text"])
            for trigram in sig:
                index.setdefault(trigram, []).append((j, len(sig)))
        best = []
        for x in cases:
            sig = signature(x["text"])
            hits = Counter(item for trigram in sig for item in index.get(trigram, []))
            best.append(max([n/(size+len(sig)-n) for (_,size),n in hits.items()] + [0]))
        result[key] = dict(rows=len(rows), exact=len(exact), jaccard_at_least_80=sum(x>=.8 for x in best),
                           max_raw_jaccard=max(best))
    return result


def permutation(a,b):
    """Two-sided paired macro F1 test. Swap arms by wording family."""
    diffs = (a-b).reshape(len(a),-1)
    diffs = diffs[np.any(diffs != 0, axis=1)]
    n = len(diffs)
    A,B = a.sum(axis=0),b.sum(axis=0)
    threshold = abs(metrics(A)["macro_f1"] - metrics(B)["macro_f1"])
    exact = n <= 16
    draws = 2 ** n if exact else 50000
    rng = np.random.default_rng(43043)
    count = 0
    for start in range(0, draws, 1024):
        end = min(start+1024, draws)
        swap = ((np.arange(start,end)[:,None]>>np.arange(n))&1) if exact else rng.integers(0,2,(end-start,n))
        shift = (swap @ diffs).reshape(-1,K,K)
        delta = abs(metrics(A-shift)["macro_f1"]-metrics(B+shift)["macro_f1"])
        count += int(np.sum(delta >= threshold-1e-12))
    return dict(changed_groups=n, exact=exact, draws=draws, extreme=count, p=count/draws if exact else (count+1)/(draws+1))


def decisions(path, cohort, arm):
    rows = read_csv(path)
    assert [r["item"] for r in rows] == [r["item"] for r in cohort], arm
    for r in rows:
        prob = np.array([float(r[k]) for k in LABELS])
        assert (prob >= 0).all() and abs(prob.sum()-1)<1e-5
        assert LABELS[prob.argmax()] == r["predicted"]
    return rows


def score(rows, pred, groups, weights):
    full = counts(rows, pred, groups)
    matrix = full.sum(axis=0)
    summary = metrics(matrix)
    boot = resample(full, weights)
    out = {k:interval(v, boot[k]) for k,v in summary.items()}
    y, yhat = [x["label"] for x in rows], [x["predicted"] for x in pred]
    f1 = f1_score(y, yhat, labels=LABELS, average=None, zero_division=0)
    assert np.isclose(f1.mean(), summary["macro_f1"])
    out.update(classes=dict(zip(LABELS, f1.tolist())), n=len(rows), correct=int(matrix.trace()),
               confusion=matrix.tolist(), read_to_action=int(matrix[::2,1::2].sum()),
               action_to_read=int(matrix[1::2,::2].sum()),
               switched_provider=sum(a.split("_")[0]!=b.split("_")[0] for a,b in zip(y,yhat,strict=True)))
    if "section" in rows[0]:
        for section in ("ordinary","mixed"):
            indices = [i for i,x in enumerate(rows) if x["section"] == section]
            out[section] = dict(n=len(indices), correct=sum(y[i]==yhat[i] for i in indices))
    if LABELS[0] in pred[0]:
        out["high_confidence_errors"] = sum(y[i]!=yhat[i] and float(p[yhat[i]]) >= .9 for i,p in enumerate(pred))
    return out, full


def average(sets, weights):
    point = np.mean([metrics(row.sum(axis=0))["macro_f1"] for row in sets])
    boot = np.mean([resample(row,weights)["macro_f1"] for row in sets],axis=0)
    return point, boot


def analyse():
    data = read_csv(OUT / "challenge.csv")
    exposed = read_csv(OUT / "exposed.csv")
    assert data == list(challenge())
    controls = read_csv(OUT / "control_predictions.csv")
    details = read_csv(OUT / "control_details.csv")
    assert [r["item"] for r in controls] == [r["item"] for r in data+exposed]
    assert set(controls[0]) == set(r["name"] for r in details) | {"item"}
    names = {r["name"]:r for r in details}
    outcomes = dict(labels=LABELS)
    for key, rows, preds in [("challenge",data,controls[:len(data)]), ("test",exposed,controls[len(data):])]:
        groups = groups_for(rows)
        weights = draws(groups)
        arms, mats = {}, {}
        for name in NEURAL:
            q = decisions(OUT / f"{name}_{key}.csv", rows, name)
            arms[name], mats[name] = score(rows,q,groups,weights)
        for name in names:
            is_policy = name.startswith(("mistakes_", "random_", "width_"))
            if is_policy and key == "test":
                continue
            assert all(int(x[name]) in range(len(LABELS)) for x in preds)
            q = [{"item":x["item"],"predicted":LABELS[int(x[name])]} for x in preds]
            if is_policy:
                mats[name] = counts(rows,q,groups)
            else:
                arms[name],mats[name] = score(rows,q,groups,weights)
            if key == "challenge":
                assert np.isclose(metrics(mats[name].sum(axis=0))["macro_f1"],float(names[name]["challenge_f1"]))
        outcomes[key] = arms
        outcomes[key+"_effect"] = paired(mats["augmented"],mats["fresh"],weights)
        if key == "test":
            continue
        outcomes["primary"] = permutation(mats["augmented"], mats["fresh"])
        outcomes["changes"] = {f"{a}_minus_{b}":paired(mats[a],mats[b],weights)["macro_f1"]
                               for a,b in [("svm_1000","svm_0"),("svm_30000","svm_1000"),("augmented","deployed"),
                                           ("augmented","svm_1000")]}
        families = {}
        curves = {}
        for k in WIDTHS:
            p,boot = average([mats[f"width_{s}_{k}"] for s in SEEDS], weights)
            families[k] = interval(p,boot)
            curves[k] = (p,boot)
        outcomes["fixed_budget"] = families
        outcomes["changes"]["width_180_minus_12"] = interval(
            curves[180][0] - curves[12][0], curves[180][1] - curves[12][1])
        feedback = {}
        for step in range(1,6):
            pa = [f"mistakes_{s}_{step}" for s in SEEDS]
            pb = [f"random_{s}_{step}" for s in SEEDS]
            assert all(names[x]["additional"] == names[y]["additional"] for x,y in zip(pa,pb,strict=True))
            a,x = average([mats[k] for k in pa],weights)
            b,y = average([mats[k] for k in pb],weights)
            feedback[step] = dict(added=np.mean([int(names[k]["additional"]) for k in pa]),
                                  corrections=interval(a,x), random=interval(b,y), delta=interval(a-b,x-y))
        outcomes["feedback"] = feedback
    c = outcomes["challenge"]
    candidate = c["augmented"]
    outcomes["requirements"] = dict(
        macro_f1=candidate["macro_f1"]["estimate"]>=.90,
        class_f1=min(candidate["classes"].values())>=.80,
        positive_interval=outcomes["challenge_effect"]["macro_f1"]["low"]>0,
        reads=candidate["read_to_action"]<=min(c["fresh"]["read_to_action"],c["deployed"]["read_to_action"]),
        regression=outcomes["test_effect"]["macro_f1"]["estimate"]>=0)
    outcomes["eligible"] = all(outcomes["requirements"].values())
    return outcomes


if __name__ == "__main__":
    if "--export" in sys.argv:
        export()
    print(json.dumps(analyse(), indent=2, allow_nan=False))
