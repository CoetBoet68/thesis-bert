import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "4"
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")

import json
import random
from pathlib import Path
from prepare import RUN, LOCAL, LABELS, SEED, digest, verified, filehash, write_csv, write_json, now

os.environ["HF_HOME"] = str(LOCAL / "downloads/intent-hf")
os.environ["MPLCONFIGDIR"] = str(RUN / "mpl")
HERE = Path(__file__).parent
PLAN = json.loads((HERE / "plan.json").read_text())


def cohort():
    rows = verified()
    if filehash(RUN / "split.csv") != PLAN["frozen_split"]:
        raise ValueError("Unexpected split")
    if filehash(RUN / "plan.json") != filehash(HERE / "plan.json"):
        raise ValueError("Plan changed")
    if json.loads((RUN / "locked.json").read_text())["plan"] != filehash(HERE / "plan.json"):
        raise ValueError("Plan hash mismatch")
    return rows


def lock():
    if (RUN / "locked.json").exists():
        cohort()
        return
    (RUN / "plan.json").write_bytes((HERE / "plan.json").read_bytes())
    rows, selected = verified(), []
    rng = random.Random(SEED)
    for label in LABELS:
        items = [r for r in rows if r["label"] == label and r["split"] == "test"]
        selected.extend(rng.sample(items, 15))
    rng.shuffle(selected)
    blinded, key = [], []
    for r in selected:
        code = digest(("blind_" + r["item"]).encode())[:10]
        blinded.append(dict(code=code, prompt=r["text"], intent=""))
        key.append(dict(code=code, item=r["item"], source_label=r["label"], group=r["group"]))
    write_csv(RUN / "annotation_key.csv", key)
    write_csv(RUN / "blind_A.csv", blinded)
    rng.shuffle(blinded)
    write_csv(RUN / "blind_B.csv", blinded)
    write_json(RUN / "locked.json", dict(utc=now(), plan=filehash(RUN / "plan.json"),
                                          split=filehash(RUN / "split.csv"),
                                          key=filehash(RUN / "annotation_key.csv")))
    cohort()


if __name__ == "__main__":
    lock()
