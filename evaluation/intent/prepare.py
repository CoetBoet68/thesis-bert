"""KAN-31. Freeze the intent corpus without training or contacting any service."""
import csv
import hashlib
import itertools
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "evaluation/intent"
RUN = Path(os.environ.get("INTENT_RUN", LOCAL / "evidence")).resolve()
DATA = ROOT / "training/initial_dataset/dataset_v3.csv"
DATA_SHA = "145ffc0daeca0b5c12ba0b34ff60a916d7702fa390655bb0194ed55730a98688"
LABELS = ["jira_context", "jira_action", "github_context", "github_action",
          "calendar_context", "calendar_action"]
SEED = 31071
FOLDS = ("train", "validation", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def filehash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def normalise(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template(text):
    """Mask variable fields in repeated constructions. Never supply masks to a model."""
    s = re.sub(r"\d+", "N", normalise(text))
    s = re.sub(r"\b[a-z]+-[a-z-]+\b", "REPO", s)
    s = re.sub(r"\b(mon|tues|wednes|thurs|fri|satur|sun)day\b", "DAY", s)
    s = re.sub(r"\b(january|february|march|april|may|june|july|august|september|"
               r"october|november|december)\b", "MONTH", s)
    s = re.sub(r"^(add|schedule|set up|block some time for|book|create) "
               r"(?:a|an|the) .+? (today|tomorrow|on N|next DAY|this DAY)\b",
               r"\1 EVENT \2", s)
    s = re.sub(r"^(find(?: all)? )(.+?)( meetings (?:this|next) week)$", r"\1EVENT\3", s)
    s = re.sub(r"^(show any|show every) .+ (i had yesterday|in my calendar this month)$",
               r"\1 EVENT \2", s)
    s = re.sub(r"^show all events that contain .+", "show all events that contain EVENT", s)
    s = re.sub(r"((?:cpg-N|pr N|pull request N) (?:in REPO )?"
               r"(?:leave a note that|with comment|with|saying|that|to say|mention that|say that)) .+",
               r"\1 BODY", s)
    s = re.sub(r"\b(?:issue|bug|epic|task|story)((?: ticket)? "
               r"(?:for|about|to track|in jira for|to)) .+", r"TYPE\1 BODY", s)
    s = re.sub(r"^(search for|look up|give me|list|pull|find|fetch|show) "
               r"(?:bugs|tasks|features|issues|requests|tickets|items|(?:bug|task|feature) tickets|"
               r"feature requests)\b.*", r"\1 TYPE QUERY", s)
    return s


def parse(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file, strict=True)
        if next(reader) != ["text", "label"]:
            raise ValueError("Unexpected header")
        rows = []
        for record, cols in enumerate(reader, 2):
            # The only recognised corruption in v3 is an unquoted state qualifier.
            if len(cols) != 2 and not (
                len(cols) == 3 and cols[-1] == "github_context" and
                cols[1] in {" any state", " open and closed", " regardless of state"}
            ):
                raise ValueError(f"Unrecognised shape at record {record}")
            text, label = ",".join(cols[:-1]).strip(), cols[-1].strip()
            if not text or label not in LABELS:
                raise ValueError(f"Missing prompt or invalid label at {record}")
            rows.append(dict(record=record, fields=len(cols), text=text, label=label,
                             key=normalise(text)))
    return rows


def deduplicate(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["key"]].append(row)
    conflicts = {k: v for k, v in by_key.items() if len({r["label"] for r in v}) > 1}
    unique = []
    for key, copies in sorted(by_key.items()):
        if key in conflicts:
            continue
        first = copies[0]
        unique.append(dict(item=digest(key.encode())[:20], text=first["text"], label=first["label"],
                           template=template(key), records=" ".join(str(r["record"]) for r in copies),
                           copies=len(copies), repaired=sum(r["fields"] > 2 for r in copies)))
    if len({r["item"] for r in unique}) != len(unique):
        raise ValueError("Identifier collision")
    return unique, conflicts


def cluster(rows):
    """Connected components for equal skeletons OR >=0.80 word-trigram Jaccard."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    templates, postings, sizes, edges = {}, defaultdict(list), [], []
    for i, row in enumerate(rows):
        join(i, templates.setdefault(row["template"], i))
        words = re.findall(r"\w+", normalise(row["text"]))
        triples = set(zip(words, words[1:], words[2:]))
        if len(words) < 3:
            triples = {tuple(words)}
        needed = Counter()
        for triple in triples:
            needed.update(postings[triple])
            postings[triple].append(i)
        sizes.append(len(triples))
        for j, overlap in sorted(needed.items()):
            union = sizes[i] + sizes[j] - overlap
            if 5 * overlap >= 4 * union:
                join(i, j)
                edges.append(dict(first=rows[j]["item"], second=row["item"],
                                  shared=overlap, union=union,
                                  cross_template=int(rows[j]["template"] != row["template"])))
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["item"]
    return edges


def partition(rows):
    """Choose assignments by size only. Do not use any prediction or model score."""
    groups = defaultdict(Counter)
    labels = {}
    for row in rows:
        g, label = row["group"], row["label"]
        if labels.setdefault(g, label) != label:
            raise ValueError("Mixed class component requires a multi-class allocation")
        groups[label][g] += 1
    rng = random.Random(SEED)
    by_group = {}
    for label in LABELS:
        weights = groups[label]
        total = sum(weights.values())
        n = len(weights)
        count = max(2, round(0.20 * n))
        if n < count * 2 + 2:
            raise ValueError(f"Too few groups for {label}")
        best = float("inf")
        for _ in range(5000):
            ids = sorted(weights)
            rng.shuffle(ids)
            parts = (ids[count * 2:], ids[:count], ids[count:count * 2])
            loss = sum((sum(weights[g] for g in x) / total - p) ** 2
                       for x, p in zip(parts, (0.60, 0.20, 0.20)))
            if loss < best:
                chosen, best = parts, loss
        for split, ids in zip(FOLDS, chosen):
            by_group.update(dict.fromkeys(ids, split))
    for row in rows:
        row["split"] = by_group[row["group"]]


def description(rows):
    return dict(records=len(rows), labels=dict(Counter(r["label"] for r in rows)),
                exact_texts=len({r["text"] for r in rows}),
                normalised_texts=len({r["key"] for r in rows}),
                normalised_excess=len(rows)-len({r["key"] for r in rows}))


def verified():
    meta = json.loads((RUN / "freeze.json").read_text())
    if meta["source_sha256"] != filehash(DATA):
        raise ValueError("Source changed")
    for name, sha in meta["files"].items():
        if filehash(RUN / name) != sha:
            raise ValueError(f"Frozen file changed: {name}")
    return read_csv(RUN / "split.csv")


def main():
    if filehash(DATA) != DATA_SHA:
        raise ValueError("Unexpected version of source data")
    if (RUN / "freeze.json").exists():
        verified()
        print("Existing split verified")
        return
    RUN.mkdir(parents=True, exist_ok=True)
    records = parse(DATA)
    unique, conflicts = deduplicate(records)
    edges = cluster(unique)
    partition(unique)
    write_csv(RUN / "split.csv", unique)
    write_csv(RUN / "near.csv", edges)
    write_json(RUN / "conflicts.json", conflicts)
    write_csv(RUN / "repaired.csv", [r for r in records if r["fields"] > 2])
    report = dict(reconstructed=description(records),
                  strict_two_fields=description([r for r in records if r["fields"] == 2]),
                  repaired_labels=dict(Counter(r["label"] for r in records if r["fields"] > 2)),
                  conflicting_keys=len(conflicts), unique=len(unique),
                  templates=len({r["template"] for r in unique}),
                  components=len({r["group"] for r in unique}),
                  near_pairs=len(edges), cross_template_pairs=sum(e["cross_template"] for e in edges),
                  partitions={})
    for fold in FOLDS:
        subset = [r for r in unique if r["split"] == fold]
        report["partitions"][fold] = {
            "rows": len(subset), "groups": len({r["group"] for r in subset}),
            "rows_per_label": dict(Counter(r["label"] for r in subset)),
            "groups_per_label": {l: len({r["group"] for r in subset if r["label"] == l})
                                 for l in LABELS}}
    write_json(RUN / "audit.json", report)
    print(json.dumps(report, indent=2))
    names = ("split.csv", "near.csv", "conflicts.json", "repaired.csv", "audit.json")
    write_json(RUN / "freeze.json", dict(utc=now(), seed=SEED, source_sha256=DATA_SHA,
                                         split_code_sha256=filehash(Path(__file__)),
                                         files={k: filehash(RUN / k) for k in names}))


if __name__ == "__main__":
    main()
