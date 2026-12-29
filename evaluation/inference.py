"""Fit the two simple baselines and classify all 1,200 requests with three checkpoints."""
import argparse
import json
import sys
from checkpoints import HERE, prepare, read, save_rows, write

args = prepare(argparse.ArgumentParser(description=__doc__))
if args.download_only:
    sys.exit(0)

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(HERE/"holdout"))
sys.path.insert(0, str(HERE/"intent"))
import baselines
from cases import make
from score import classify, SEED

torch.set_num_threads(5)
data = HERE/"holdout"
rows = read(data/"holdout.jsonl")
assert len(rows) == 1200 and rows == make()
train = json.loads((data/"development.json").read_text())["training"]
svm = baselines.fit([{"text": text, "label": label} for text, label in train])
texts = [r["text"] for r in rows]
records = [{"id": r["id"], "keyword": baselines.rule(r["text"]), "svm": guess}
           for r, guess in zip(rows, svm.predict(texts), strict=True)]
with torch.inference_mode():
    for key in ("deployed", "arctic", "lower"):
        path = args.cache/key
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        for start in range(0, len(texts), 48):
            inputs = tok(texts[start:start+48], padding=True, return_tensors="pt")
            labels = model(**inputs).logits.argmax(-1).tolist()
            for item, label in zip(records[start:start+48], labels, strict=True):
                item[key] = model.config.id2label[label]
        print("Classified", len(records), "requests with", key, flush=True)
        del model
save_rows(args.out/"intent.jsonl", records)
scores = {}
classify(rows, {r["id"]: r for r in records}, np.random.default_rng(SEED),
         sorted({r["label"] for r in rows}), scores)
write(args.out/"classification.json", scores)
reference = read(data/"predictions/intent.jsonl")
assert [r["id"] for r in records] == [r["id"] for r in reference]
diff = {}
for key, score in scores.items():
    diff[key] = [r["id"] for r, ref in zip(records, reference) if r[key] != ref[key]]
    print(key, score["correct"], "of 1200, macro F1 %.4f" % score["macro_f1"]["estimate"],
          "changed predictions:", len(diff[key]))
write(args.out/"differences.json", diff)
