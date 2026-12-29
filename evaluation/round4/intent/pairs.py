"""Secondary read/action contrasts. Keep the two wordings together per family."""
from data import HERE, PRIVATE, LABELS, FIELDS, distinct, forms, write_csv, write_json, filehash, now
from augment import inputs

SLOTS = [
    ("ARK-665", "rail passes", "Ellis", 917, "sunrise/sky", "we have a green light", "next Saturday", "08:35", "09:55"),
    ("TAN-831", "activity audit", "Caspar", 504, "mesa/point", "give us a heads up", "next Sunday", "10:25", "12:20"),
    ("SKY-796", "transport claims", "Helena", 803, "cliff/zen", "another fix is coming", "Sunday", "13:25", "14:35"),
    ("PIP-837", "new sensors", "Amal", 364, "plain/rose", "the output is wrong", "Saturday", "15:50", "16:55")]


def contrasts():
    templates = forms("counterfactual.txt")
    assert all(len(x)==12 for x in templates.values())
    for provider in range(3):
        for i in range(12):
            for j,slots in enumerate(SLOTS):
                for flag in range(2):
                    name = LABELS[provider*2+flag]
                    group = f"p{provider}-{i+1:02}"
                    yield dict(item=f"{group}-{j}-{flag}", group=group, label=name,
                               text=templates[name][i].format(**dict(zip(FIELDS, slots, strict=True))))


if __name__ == "__main__":
    path = PRIVATE / "contrasts.csv"
    assert not path.exists()
    folds, added, challenge = inputs()
    rows = list(contrasts())
    distinct(sum(folds.values(), [])+added+challenge+rows)
    write_csv(path, rows)
    manifest = dict(recorded=now(), size=len(rows), sha256=filehash(path),
                    source_sha256=filehash(HERE/"counterfactual.txt"),
                    purpose="Paired interpretation stress test. Both variants of a pair must be correct. Diagnostic only.")
    write_json(PRIVATE / "contrasts.json", manifest)
    print(manifest)
