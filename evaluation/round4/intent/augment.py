"""Generate 30,000 synthetic labels using reproducible, nested balanced prefixes."""
import json
import random
from collections import Counter
import re
import hashlib
from data import (HERE, PRIVATE, PREVIOUS, LABELS, SIZES, forms, now, filehash, read_csv,
                  write_csv, write_json, previous, distinct, normalise, challenge)

TOPICS = [f"{a} {b}" for a in "image order address video profile keyboard draft inbox cart pricing asset receipt export service community".split()
          for b in "search filters reports views lists tracking buttons retries release transfer options selector settings access".split()]
PEOPLE = "Jon Eve Paul Lee Ali Vera Yusuf Tom Ian Rowan Ana Zofia Jay Cass Rene Kiara Nora Theo Luc Clara Guy Vince Ida Pat Stefan Lewis".split()
NOTES = ["the build needs work", "this is ready", "please update the screenshot", "we can ship this week",
         "the report uses the wrong format", "the tests look fine", "the sample works", "please try a smaller input",
         "the change is blocked", "the colour needs adjustment", "please check the last change", "the issue was resolved"]
DAYS = ["tomorrow", "next week", "next month", "today", "tomorrow morning", "tomorrow afternoon", "next Friday",
        "on Monday", "on Tuesday", "on Thursday", "on Friday", "next Wednesday", "next Thursday", "later today"]
PREFIX = ["", "Hey, ", "Quick one. ", "Please help me. ", "If possible, ", "Hi. ", "Before we continue, ", "Assistant, "]
SUFFIX = ["", " Thanks.", " Thank you.", " It's for the team."]


def fresh_slots(prng):
    choose = prng.choice
    return dict(key=choose(["SVC", "EDGE", "DOCK", "RAIL"]) + "-" + str(prng.randint(10,480)),
                topic=choose(TOPICS), person=choose(PEOPLE), num=prng.randint(10,269),
                repo=choose(["alpha", "violet", "river", "depot", "pulse"]) + "/" + choose("app core ui sdk tests js docs runner dashboard".split()),
                msg=choose(NOTES), day=choose(DAYS), start=f"{prng.randint(8,12):02}:{choose(['00','15','45'])}",
                end=f"{prng.randint(13,17):02}:{choose(['00','30'])}")


def signature(text):
    return set(zip(*(re.findall(r"[\w]+", normalise(text))[i:] for i in range(3))))


def make():
    rng = random.Random(4300)
    forms_by_class = forms("training.txt")
    assert all(len(forms_by_class[k]) == 30 for k in LABELS)
    prior = sum(previous().values(), [])
    seen = {normalise(row["text"]) for row in prior}
    groups = []
    i = 0
    while i < 30000:
        if i % 180 == 0:
            order = {k:rng.sample(range(30), 30) for k in LABELS}
        for key in LABELS:
            g = order[key][(i%180)//6]
            template = forms_by_class[key][g]
            for attempt in range(2000):
                text = rng.choice(PREFIX) + template.format(**fresh_slots(rng)) + rng.choice(SUFFIX)
                value = normalise(text)
                if value not in seen:
                    break
            else:
                raise RuntimeError(f"No new text possible for {g} in {key}")
            seen.add(value)
            groups.append(dict(item=f'a{i+1:05}',group=f'a{LABELS.index(key)}-{g+1:02}',label=key,text=text))
            i += 1
    return groups


def freeze():
    path = PRIVATE / "augmented.csv"
    assert not path.exists()
    c = json.loads((PRIVATE / "challenge.json").read_text())
    assert c["challenge_sha256"] == filehash(PRIVATE / "challenge.csv")
    assert c["templates_sha256"] == filehash(HERE / "challenge.txt")
    assert c["protocol_sha256"] == filehash(HERE / "protocol.md")
    rows = make()
    distinct(rows + list(challenge()) + sum(previous().values(), []))
    assert len(rows) == SIZES[-1]
    write_csv(path, rows)
    spec = dict(recorded=now(), plan=c, rows=len(rows), sha256=filehash(path),
                files={x:filehash(HERE/x) for x in ["training.txt", "augment.py", "neural.py"]},
                sizes={n:dict(labels=dict(Counter(x["label"] for x in rows[:n])),
                              groups=len({x["group"] for x in rows[:n]})) for n in SIZES})
    write_json(PRIVATE / "freeze.json", spec)
    print("Frozen", spec["recorded"], spec["sha256"])


def inputs():
    lock = json.loads((PRIVATE / "freeze.json").read_text())
    path = PRIVATE / "augmented.csv"
    assert filehash(path) == lock["sha256"]
    assert filehash(PRIVATE / "challenge.csv") == lock["plan"]["challenge_sha256"]
    return previous(), read_csv(path), read_csv(PRIVATE / "challenge.csv")


if __name__ == "__main__":
    freeze()
