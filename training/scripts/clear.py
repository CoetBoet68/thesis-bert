#!/usr/bin/env python3
import os
import sys
from pathlib import Path
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

ENV_PATH = Path(".env")
SCHEMA_SQL = Path("sql/schema.sql")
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
    df = df.dropna(subset=["text","label"]).copy()
    df["text"] = df["text"].astype(str).strip()
    df["label"] = df["label"].astype(str).strip()
    return df

def main():
    load_env()

    host = os.getenv("POSTGRES_HOST")
    port = int(os.getenv("POSTGRES_PORT"))
    db = os.getenv("POSTGRES_DB")
    user = os.getenv("POSTGRES_USER")
    pwd = os.getenv("POSTGRES_PASSWORD")

    if len(sys.argv) != 2:
        print("usage: upload_dataset.py file.csv")
        sys.exit(1)

    df = pd.read_csv(
        sys.argv[1],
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
        print(f"Inserted {len(rows)} rows")
    except:
        conn.rollback()
        raise
    finally:
        conn.close()

if __name__ == "__main__":
    main()
