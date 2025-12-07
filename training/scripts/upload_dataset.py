#!/usr/bin/env python3
import os
import sys
from pathlib import Path
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv
import re

ENV_PATH = Path(".env")
SCHEMA_SQL = Path("sql/schema.sql")

DATASET_DIR = Path("initial_dataset")

SOURCE_TAG = "initial_csv"

def load_env():
    load_dotenv(ENV_PATH, override=True)

def normalize_columns(df):
    ren = {}
    for c in df.columns:
        lc = str(c).strip().lower()
        if lc == "text":
            ren[c] = "text"
        if lc in ("label", "labels", "tag"):
            ren[c] = "label"

    df = df.rename(columns=ren)

    if "text" not in df or "label" not in df:
        raise SystemExit("CSV must contain text,label")

    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    return df



def select_dataset_file() -> Path:
    if not DATASET_DIR.exists():
        raise SystemExit(f"Directory not found: {DATASET_DIR}")

    pattern = re.compile(r"dataset_v(\d+)\.csv$", re.IGNORECASE)

    versions = []
    for file in DATASET_DIR.iterdir():
        if not file.is_file():
            continue
        m = pattern.match(file.name)
        if m:
            v = int(m.group(1))
            versions.append((v, file))

    if not versions:
        raise SystemExit(f"No dataset_v*.csv files found in {DATASET_DIR}")

    versions.sort(key=lambda x: x[0])

    print("Available dataset versions:")
    for v, f in versions:
        print(f"  {v}) {f.name}")

    raw = input("Select version number: ").strip()
    if not raw.isdigit():
        raise SystemExit("Invalid selection.")

    sel = int(raw)
    for v, f in versions:
        if v == sel:
            return f

    raise SystemExit("Version number not found.")


def main():
    load_env()

    host = os.getenv("POSTGRES_HOST")
    port = int(os.getenv("POSTGRES_PORT"))
    db = os.getenv("POSTGRES_DB")
    user = os.getenv("POSTGRES_USER")
    pwd = os.getenv("POSTGRES_PASSWORD")

    # Ask user to pick dataset version
    csv_file = select_dataset_file()
    print(f"Loading: {csv_file}")

    df = pd.read_csv(
        csv_file,
        engine="python",
        sep=",",
        quotechar='"',
        escapechar="\\",
        on_bad_lines="skip",
    )

    df = normalize_columns(df)
    rows = [(t, l, SOURCE_TAG) for t, l in df[["text","label"]].itertuples(index=False, name=None)]

    conn = psycopg2.connect(
        host=host,
        port=port,
        dbname=db,
        user=user,
        password=pwd,
    )
    conn.autocommit = False

    try:
        with conn.cursor() as cur:
            with SCHEMA_SQL.open() as f:
                cur.execute(f.read())

            execute_values(
                cur,
                "INSERT INTO bert_training(text,label,source) VALUES %s",
                rows,
                page_size=1000,
            )

        conn.commit()
        print(f"Inserted {len(rows)} rows into bert_training")
    except:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
