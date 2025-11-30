#!/usr/bin/env python3
import os
import sys
import json
import tempfile
from pathlib import Path

from dotenv import load_dotenv
import boto3
import psycopg2
from psycopg2.extras import RealDictCursor

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ENV_PATH = Path(".env")


def load_env():
    load_dotenv(ENV_PATH, override=True)


def connect_pg():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=int(os.getenv("POSTGRES_PORT")),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )


def build_s3():
    s3 = boto3.client(
        "s3",
        region_name=os.getenv("SCW_S3_REGION"),
        endpoint_url=os.getenv("SCW_S3_ENDPOINT"),
        aws_access_key_id=os.getenv("SCW_S3_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("SCW_S3_SECRET_KEY"),
    )
    return s3, os.getenv("SCW_S3_BUCKET"), os.getenv("SCW_S3_PREFIX").strip("/")


def list_models(s3, bucket, prefix):
    base = f"{prefix}/"
    runs = set()
    pag = s3.get_paginator("list_objects_v2")
    for page in pag.paginate(Bucket=bucket, Prefix=base):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(base):]
            root = rel.split("/", 1)[0]
            if root:
                runs.add(root)
    return sorted(runs)


def download_model_dir(s3, bucket, prefix, run):
    base = f"{prefix}/{run}/"
    tmp_root = Path(tempfile.mkdtemp(prefix=f"bert_test_{run}_"))
    model_root = tmp_root / run
    pag = s3.get_paginator("list_objects_v2")
    for page in pag.paginate(Bucket=bucket, Prefix=base):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(base):]
            if not rel:
                continue
            dst = model_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(dst))
    return model_root


def load_label_info(model_dir):
    lm = model_dir / "label_map.json"
    if lm.exists():
        return json.load(lm.open())["labels"]
    cfg = json.load((model_dir / "config.json").open())
    id2 = cfg["id2label"]
    return [id2[str(i)] for i in range(len(id2))]


def load_manifest(model_dir):
    m = model_dir / "manifest.json"
    if m.exists():
        return json.load(m.open())
    return {}


def build_model(model_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()
    return tokenizer, model, device


def predict_intent(tok, model, device, labels, text, ml, k=3):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=ml)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        p = F.softmax(model(**enc).logits, dim=-1)[0].cpu().numpy()
    idx = sorted(enumerate(p), key=lambda x: x[1], reverse=True)
    top = [(labels[i], float(prob)) for i, prob in idx[:k]]
    return top[0][0], top[0][1], top


def get_random_examples(conn, labels):
    out = {}
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        for lbl in labels:
            cur.execute(
                "SELECT text FROM bert_training WHERE label=%s ORDER BY random() LIMIT 1",
                (lbl,),
            )
            row = cur.fetchone()
            if row:
                out[lbl] = row["text"]
    return out


def main():
    load_env()
    s3, bucket, prefix = build_s3()

    models = list_models(s3, bucket, prefix)
    if not models:
        print("No models found in bucket")
        return

    print("Available models:\n")
    for i, m in enumerate(models, start=1):
        print(f"  {i}) {m}")

    sel = input("\nSelect model number: ").strip()
    if not sel:
        print("Aborted")
        return

    try:
        run = models[int(sel) - 1]
    except Exception:
        print("Invalid selection")
        return

    print(f"\nUsing model: {run}")
    model_dir = download_model_dir(s3, bucket, prefix, run)
    labels = load_label_info(model_dir)
    manifest = load_manifest(model_dir)
    ml = int(manifest.get("hyperparams", {}).get("max_length", 192))

    tok, model, device = build_model(model_dir)

    print("\n=== Quick sanity check (1 random example per label) ===")
    conn = connect_pg()
    samples = get_random_examples(conn, labels)
    conn.close()

    if not samples:
        print("No samples found in bert_training")
    else:
        for lbl in labels:
            t = samples.get(lbl)
            if not t:
                print(f"\n[CHECK] {lbl}: no sample in DB")
                continue
            pred, prob, top = predict_intent(tok, model, device, labels, t, ml, 3)
            print("\n--------------------------------------------------")
            print(f"True label : {lbl}")
            print(f"Text       : {t}")
            print(f"Predicted  : {pred} (p={prob:.3f})")
            print("Top-3:")
            for n, p in top:
                print(f"  {n:20s} {p:.3f}")
        print("\n=== End sanity check ===\n")

    print("=== Interactive testing ===")
    print("Type a message to classify it.")
    print("Type 'q' or 'quit' to exit.\n")

    while True:
        line = input("> ").strip()
        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            print("Exiting.")
            break
        pred, prob, top = predict_intent(tok, model, device, labels, line, ml, 5)
        print(f"\nPredicted: {pred} (p={prob:.3f})")
        print("Top-5:")
        for n, p in top:
            print(f"  {n:20s} {p:.3f}")
        print("")


if __name__ == "__main__":
    main()
