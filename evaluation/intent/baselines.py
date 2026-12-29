"""Fixed comparators, reconstruction diagnostics and an offline label replay."""
from collections import Counter
import math
from pathlib import Path
import random
import re

from protocol import cohort
from prepare import RUN, DATA, LABELS, parse, normalise, template, write_csv, write_json, filehash, now
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

SEEDS = (42, 17, 71, 91, 137)


def random_split(records):
    train, test = train_test_split(records, test_size=0.25, random_state=42,
                                    stratify=[r["label"] for r in records])
    keys = {r["key"] for r in train}
    skeletons = {template(key) for key in keys}
    distinct = {r["key"] for r in test}
    return dict(train=len(train), test=len(test), train_distinct=len(keys),
                test_distinct=len(distinct), within_test_excess=len(test) - len(distinct),
                test_rows_matching_train=sum(r["key"] in keys for r in test),
                test_distinct_matching_train=len(distinct & keys),
                test_templates_matching_train_rows=sum(template(r["key"]) in skeletons for r in test),
                test_records=[r["record"] for r in test])


def rule(text):
    """Fixed corpus-informed heuristic. No inferred slots, IDs or labels as features."""
    s = normalise(text)
    if re.search(r"\b(github|prs?|pull requests?)\b", s):
        write = re.search(r"\b(comment|say|mention|note)\b", s)
        return "github_action" if write else "github_context"
    if re.search(r"\b(jira|[a-z]+-\d+|tickets?|bugs?|issues?|epics?|stories|story|tasks?|features?)\b", s):
        write = re.search(r"\b(add|post|update|open|create|file|raise|log|leave|drop|need|needs|wants)\b"
                          r"|^(please )?comment\b", s)
        return "jira_action" if write else "jira_context"
    if re.search(r"\b(schedule|book|set up|create|block|add)\b", s):
        return "calendar_action"
    if re.search(r"\b(calendar|meetings?|events?|today|tomorrow|yesterday|standup|weekend|sessions?)\b", s):
        return "calendar_context"
    return "jira_context"


def fit(rows):
    estimator = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True),
        LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=42))
    return estimator.fit([r["text"] for r in rows], [r["label"] for r in rows])


def predict(estimator, rows):
    return estimator.predict([r["text"] for r in rows]).tolist()


def dose_groups(rows, seed):
    rng = random.Random(seed)
    groups = {}
    for label in LABELS:
        g = sorted({r["group"] for r in rows if r["label"] == label})
        rng.shuffle(g)
        groups[label] = g
    for i in range(1, 6):
        chosen = {item for g in groups.values() for item in g[:math.ceil(i * len(g) / 5)]}
        yield [r for r in rows if r["group"] in chosen]


def replay(train, test):
    scores, stream, raw = [], [], []
    expected = [r["label"] for r in test]
    for seed in SEEDS:
        seen, errors = set(), []
        for i, batch in enumerate(dose_groups(train, seed), 1):
            incoming = [r for r in batch if r["item"] not in seen]
            predictions = predict(previous, incoming) if seen else [""] * len(incoming)
            for row, pred in zip(incoming, predictions, strict=True):
                keep = pred != row["label"]
                stream.append(dict(seed=seed, step=i, item=row["item"], prior=pred,
                                   retained=int(keep)))
                if keep:
                    errors.append(row)
                seen.add(row["item"])
            for name, items in (("all", batch), ("corrections", errors)):
                model = fit(items)
                if name == "corrections":
                    previous = model
                y = predict(model, test)
                scores.append(dict(seed=seed, step=i, policy=name, revealed=len(batch),
                                   train_n=len(items), groups=len({r["group"] for r in items}),
                                   accuracy=accuracy_score(expected, y),
                                   macro_f1=f1_score(expected, y, labels=LABELS, average="macro",
                                                     zero_division=0)))
                raw.extend(dict(seed=seed, step=i, policy=name, item=row["item"], predicted=pred)
                           for row, pred in zip(test, y, strict=True))
    write_csv(RUN / "dose.csv", scores)
    write_csv(RUN / "dose_stream.csv", stream)
    write_csv(RUN / "dose_predictions.csv", raw)


def main():
    rows = cohort()
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    records = parse(DATA)
    meta = dict(started=now(), sklearn=sklearn.__version__,
                script_sha256=filehash(Path(__file__)), plan_sha256=filehash(RUN / "plan.json"))
    write_json(RUN / "leakage.json", dict(
        strict_two_fields=random_split([r for r in records if r["fields"] == 2]),
        reconstructed=random_split(records)))
    majority = Counter(r["label"] for r in train).most_common(1)[0][0]
    meta["majority"] = majority
    model = fit(train)
    for fold in ("validation", "test"):
        subset = [r for r in rows if r["split"] == fold]
        for name, preds in (("majority", [majority] * len(subset)),
                            ("rules", [rule(r["text"]) for r in subset]),
                            ("svm", predict(model, subset))):
            write_csv(RUN / f"{name}_{fold}.csv",
                      [dict(item=r["item"], predicted=p) for r, p in zip(subset, preds, strict=True)])
    replay(train, test)
    write_json(RUN / "baselines.json", dict(meta, finished=now()))


if __name__ == "__main__":
    main()
