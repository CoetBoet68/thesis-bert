"""An equal-step control, replication on new forms and read/action stress checks."""
import json
import shutil
import sys
import numpy as np
from data import HERE, PRIVATE, EVIDENCE, LABELS, previous, filehash, write_csv, write_json, read_csv, challenge
from augment import inputs
from holdout import release
from pairs import contrasts
from report import OUT, NEURAL, decisions, score, permutation, overlap, draws, groups_for, paired, interval
from statistics_intent import counts

ROOT = OUT / "second"
MODELS = [*NEURAL, "focused"]


def export():
    assert not ROOT.exists()
    folds, added, cases = inputs()
    ROOT.mkdir()
    for path in ["contrasts.csv", "contrasts.json", "release.csv", "release.json", "focused.json"]:
        shutil.copyfile(PRIVATE / path, ROOT / path)
    for path in ["matched", "followup"]:
        src = PRIVATE / path
        for file in ("inference.json", "fresh.json", "fresh_curve.csv", "fresh_batches.csv", "fresh_test.csv"):
            shutil.copyfile(src/file, ROOT/(path+"_"+file))
    for file in ["matched_challenge.csv","lock.json"]:
        shutil.copyfile(PRIVATE/"matched"/file, ROOT/file)
    for model in MODELS:
        shutil.copyfile(PRIVATE/"followup"/(model+"_challenge.csv"), ROOT/(model+"_combined.csv"))
    pool = added + read_csv(PRIVATE/"focused.csv")[3200:] + cases
    audit = {k:overlap(folds,pool,rows,extra=["training.txt","contrast-training.txt","challenge.txt"],test=file)
             for k,rows,file in [("b",list(release()),"release.txt"),("pairs",list(contrasts()),"counterfactual.txt")]}
    write_json(ROOT/"overlap.json",audit)


def pair_summary(rows, pred):
    assert [r["item"] for r in rows] == [r["item"] for r in pred]
    realised = []
    for i in range(0,len(rows),2):
        a,b = rows[i:i+2]
        assert a["item"][:-1] == b["item"][:-1]
        assert LABELS.index(b["label"]) == LABELS.index(a["label"])+1
        assert a["label"].endswith("_context")
        p,q = (x["predicted"] for x in pred[i:i+2])
        realised.append((p==a["label"],q==b["label"],p.endswith("_action"),p==q))
    y = np.array(realised)
    assert y.shape == (144,4)
    joint = y[:,:2].all(axis=1).reshape(3,12,4)
    rng = np.random.default_rng(43043)
    boot = np.mean([fam[rng.integers(0,len(fam),size=(10000,len(fam)))].mean(axis=(1,2))
                    for fam in joint],axis=0)
    return dict(pairs=len(y),read_correct=int(y[:,0].sum()),write_correct=int(y[:,1].sum()),
                read_to_action=int(y[:,2].sum()),same_prediction=int(y[:,3].sum()),
                both=int(joint.sum()),by_provider=joint.sum(axis=(1,2)).tolist(),
                joint_accuracy=interval(joint.mean(),boot))


def analyse():
    A = list(challenge())
    B = list(release())
    P = list(contrasts())
    old = read_csv(OUT/"exposed.csv")
    assert B == read_csv(ROOT/"release.csv") and P == read_csv(ROOT/"contrasts.csv")
    raw = {}
    report = {}
    for model in MODELS:
        records = B + P + (A if model == "focused" else [])
        combined = decisions(ROOT / f"{model}_combined.csv",records,model)
        source = ROOT/"followup_fresh_test.csv" if model=="focused" else OUT/f"{model}_test.csv"
        raw[model] = dict(
            B=combined[:len(B)], pairs=combined[len(B):len(B)+len(P)],
            A=combined[len(B)+len(P):] if model=="focused" else decisions(OUT/f"{model}_challenge.csv",A,model),
            old=decisions(source,old,model))
    raw["matched"] = dict(A=decisions(ROOT/"matched_challenge.csv",A,"matched"),
                          old=decisions(ROOT/"matched_fresh_test.csv",old,"matched"))
    report["pairs"] = {m:pair_summary(P,raw[m]["pairs"]) for m in MODELS}
    for key,rows in [("A",A),("B",B),("old",old)]:
        groups = groups_for(rows)
        weights = draws(groups)
        cms, arms = {}, {}
        for m, inputs in raw.items():
            if key not in inputs:
                continue
            arms[m], cms[m] = score(rows,inputs[key],groups,weights)
        report[key] = arms
        effects = {f"focused_minus_{m}":paired(cms["focused"],cms[m],weights)["macro_f1"] for m in NEURAL}
        if "matched" in cms:
            effects["augmented_minus_matched"] = paired(cms["augmented"],cms["matched"],weights)["macro_f1"]
        if key == "B":
            effects["permutation"] = permutation(cms["focused"],cms["fresh"])
        report[key+"_effects"] = effects
    trial = report["B"]
    y = trial["focused"]
    report["requirements"] = dict(
        macro_f1=y["macro_f1"]["estimate"]>=.90,
        class_f1=min(y["classes"].values())>=.80,
        positive_interval=report["B_effects"]["focused_minus_fresh"]["low"]>0,
        reads=y["read_to_action"]<=min(trial[m]["read_to_action"] for m in NEURAL),
        regression_a=report["A_effects"]["focused_minus_augmented"]["estimate"]>=0,
        regression_old=report["old_effects"]["focused_minus_augmented"]["estimate"]>=0,
        regression_old_fresh=report["old_effects"]["focused_minus_fresh"]["estimate"]>=0)
    report["eligible"] = all(report["requirements"].values())
    return report


if __name__=="__main__":
    if "--export" in sys.argv:
        export()
    print(json.dumps(analyse(), allow_nan=False,indent=2))
