"""Freeze the follow-up before synthesising the additional contrasts."""
from data import HERE, PRIVATE, FIELDS, LABELS, forms, write_csv, write_json, filehash, distinct, now
from augment import inputs
from pairs import contrasts

SLOTS = [
    ("CAT-836", "message retention", "Sven", 739, "port/wave", "we can reproduce it", "Thursday", "07:15", "09:20"),
    ("FIX-901", "data quality", "Matteo", 630, "wind/ace", "it's good to go", "Monday", "10:40", "11:55"),
    ("LOW-793", "street maps", "Esther", 845, "mole/grain", "the results differ", "Tuesday", "12:45", "14:30"),
    ("KID-691", "student funding", "Sofia", 475, "rain/hen", "we'll discuss it in person", "Friday", "15:45", "17:25")]


def release():
    for k,templates in forms("release.txt").items():
        assert len(templates) == 16
        for i,tmpl in enumerate(templates):
            group = f"b{LABELS.index(k)}-{i+1:02}"
            for j,slots in enumerate(SLOTS):
                yield dict(item=f"{group}-{j}",group=group,label=k,section="mixed" if i>=12 else "ordinary",
                           text=tmpl.format(**dict(zip(FIELDS,slots,strict=True))))


if __name__ == "__main__":
    path = PRIVATE / "release.csv"
    assert not path.exists()
    folds, added, challenge = inputs()
    rows = list(release())
    distinct(sum(folds.values(), [])+added+challenge+list(contrasts())+rows)
    write_csv(path, rows)
    manifest = dict(recorded=now(), size=len(rows), sha256=filehash(path),
                    source_sha256=filehash(HERE/"release.txt"),plan_sha256=filehash(HERE/"second.md"))
    write_json(PRIVATE / "release.json", manifest)
    print(manifest)
