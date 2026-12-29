"""Descriptive metrics and group-aware paired inference, using saved predictions only."""
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from protocol import cohort
from prepare import RUN, LABELS, SEED, read_csv, write_csv, write_json, filehash, now
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

DRAWS = 10000
K = len(LABELS)
MODELS = ["majority", "rules", "svm", "fresh", "replicate1", "replicate2", "deployed"]


def groups_for(rows):
    by_id = {}
    for r in rows:
        if by_id.setdefault(r["group"], r["label"]) != r["label"]:
            raise ValueError("Mixed group")
    return dict(sorted(by_id.items()))


def draws(groups, n=DRAWS):
    """Resample groups with replacement inside each of the six source-label strata."""
    rng = np.random.default_rng(SEED)
    weights = np.zeros((n, len(groups)), dtype=float)
    for label in LABELS:
        indices = [i for i, v in enumerate(groups.values()) if v == label]
        k = len(indices)
        if k == 0:
            raise ValueError("Missing stratum")
        weights[:, indices] = rng.multinomial(k, [1 / k] * k, size=n)
    return weights


def counts(rows, predictions, groups):
    by_id = {r["item"]: r["predicted"] for r in predictions}
    if set(by_id) != {r["item"] for r in rows} or len(by_id) != len(predictions):
        raise ValueError("Missing, foreign or repeated prediction IDs")
    cm = np.zeros((len(groups), K, K), dtype=int)
    indices = {group: i for i, group in enumerate(groups)}
    for row in rows:
        cm[indices[row["group"]], LABELS.index(row["label"]),
           LABELS.index(by_id[row["item"]])] += 1
    return cm


def metrics(cm):
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(axis=-2) + cm.sum(axis=-1)
    f1 = np.divide(2 * diag, den, out=np.zeros_like(den, dtype=float), where=den != 0)
    return dict(accuracy=diag.sum(axis=-1) / cm.sum(axis=(-2, -1)),
                macro_f1=f1.mean(axis=-1))


def resample(cm, weights):
    return metrics((weights @ cm.reshape(len(cm), -1)).reshape(-1, K, K))


def interval(value, samples):
    lo, hi = np.quantile(samples, (0.025, 0.975))
    return dict(estimate=float(value), low=float(lo), high=float(hi))


def paired(a, b, weights):
    point_a, point_b = metrics(a.sum(axis=0)), metrics(b.sum(axis=0))
    boot_a, boot_b = resample(a, weights), resample(b, weights)
    return {k: interval(point_a[k] - point_b[k], boot_a[k] - boot_b[k]) for k in point_a}


def permutation(a, b):
    """Two-sided test of exchangeability within paired components for macro F1."""
    delta = (a - b).reshape(len(a), -1)
    delta = delta[np.any(delta != 0, axis=1)]
    n = len(delta)
    base_a, base_b = a.sum(axis=0), b.sum(axis=0)
    observed = abs(metrics(base_a)["macro_f1"] - metrics(base_b)["macro_f1"])
    exact = n <= 18
    num = (2 ** n) if exact else 50000
    rng = np.random.default_rng(SEED)
    count = 0
    for start in range(0, num, 2048):
        end = min(start + 2048, num)
        if exact:
            swaps = (np.arange(start, end)[:, None] >> np.arange(n)) & 1
        else:
            swaps = rng.integers(0, 2, (end - start, n))
        diff = (swaps @ delta).reshape(-1, K, K)
        values = abs(metrics(base_a - diff)["macro_f1"] - metrics(base_b + diff)["macro_f1"])
        count += int(np.sum(values >= observed - 1e-12))
    return dict(differing_group_counts=n, exact=exact, draws=num, extreme=count,
                p=(count / num if exact else (count + 1) / (num + 1)))


def report_model(name, rows, predictions, cm, groups, weights):
    by_id = {r["item"]: r["predicted"] for r in predictions}
    y = [r["label"] for r in rows]
    pred = [by_id[r["item"]] for r in rows]
    confusion = confusion_matrix(y, pred, labels=LABELS)
    if not np.array_equal(confusion, cm.sum(axis=0)):
        raise ValueError("Conflicting confusion matrix")
    stats = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    point, boot = metrics(confusion), resample(cm, weights)
    if abs(stats["macro avg"]["f1-score"] - point["macro_f1"]) > 1e-10:
        raise ValueError("Conflicting macro F1")
    out = {k: interval(v, boot[k]) for k, v in point.items()}
    out.update(correct=int(np.trace(confusion)), total=len(rows), confusion=confusion.tolist(),
               report=stats, group_equal_accuracy=float(metrics(cm)["accuracy"].mean()))
    miss = [dict(item=r["item"], group=r["group"], label=r["label"], prediction=p)
            for r, p in zip(rows, pred, strict=True) if r["label"] != p]
    out["errors"] = miss
    out["error_groups"] = len({r["group"] for r in miss})
    return out


def dose_report(rows, groups, weights):
    raw = defaultdict(list)
    for r in read_csv(RUN / "dose_predictions.csv"):
        raw[r["policy"], int(r["step"]), r["seed"]].append(r)
    by_condition = defaultdict(list)
    for row in read_csv(RUN / "dose.csv"):
        by_condition[row["policy"], int(row["step"])].append(row)
    summary, effects, point_means, boot_means = [], {}, {}, {}
    for (policy, step), items in sorted(by_condition.items()):
        computed = [counts(rows, raw[policy, step, r["seed"]], groups) for r in items]
        result = dict(policy=policy, step=step, n_seeds=len(items),
                      revealed_mean=mean(float(r["revealed"]) for r in items),
                      train_mean=mean(float(r["train_n"]) for r in items))
        boot = [resample(cm, weights) for cm in computed]
        for metric in ("macro_f1", "accuracy"):
            values = [metrics(cm.sum(axis=0))[metric] for cm in computed]
            if not np.allclose(values, [float(r[metric]) for r in items]):
                raise ValueError("Replay metrics disagree with saved predictions")
            arr = np.mean([b[metric] for b in boot], axis=0)
            point_means[policy, step, metric] = mean(values)
            boot_means[policy, step, metric] = arr
            result.update({metric + "_mean": mean(values), metric + "_sd": stdev(values),
                           metric + "_min": min(values), metric + "_max": max(values)})
        summary.append(result)
    write_csv(RUN / "dose_summary.csv", summary)
    for second, first in [(("all", 5), ("all", 1)), (("corrections", 5), ("corrections", 1)),
                          (("corrections", 5), ("all", 5))]:
        key = f"{second[0]}_{second[1]}_minus_{first[0]}_{first[1]}"
        effects[key] = {}
        for metric in ("macro_f1", "accuracy"):
            a, b = (*second, metric), (*first, metric)
            effects[key][metric] = interval(point_means[a] - point_means[b],
                                            boot_means[a] - boot_means[b])
    return effects


def main():
    rows = [r for r in cohort() if r["split"] == "test"]
    groups = groups_for(rows)
    weights = draws(groups)
    results, cms, group_table = {}, {}, []
    for name in MODELS:
        path = RUN / f"{name}_test.csv"
        if not path.exists():
            continue
        predictions = read_csv(path)
        cm = counts(rows, predictions, groups)
        cms[name] = cm
        results[name] = report_model(name, rows, predictions, cm, groups, weights)
        for group, matrix in zip(groups, cm, strict=True):
            group_table.append(dict(model=name, group=group, label=groups[group],
                                    correct=int(np.trace(matrix)), total=int(matrix.sum())))
    write_csv(RUN / "group_results.csv", group_table)
    combined = dict(utc=now(), script_sha256=filehash(Path(__file__)), labels=LABELS,
                    test_n=len(rows), groups=len(groups), models=results,
                    pending=[name for name in MODELS if name not in results],
                    dose_effects=dose_report(rows, groups, weights))
    if "fresh" in cms:
        combined["fresh_minus_svm"] = paired(cms["fresh"], cms["svm"], weights)
        combined["primary_permutation"] = permutation(cms["fresh"], cms["svm"])
    write_json(RUN / "results.json", combined)
    for label, item in results.items():
        print(label, item["correct"], item["macro_f1"], item["accuracy"])
    print("Pending", combined["pending"])


if __name__ == "__main__":
    main()
