#!/usr/bin/env python3
import os
import sys
import json
import tempfile
import platform
import subprocess
from pathlib import Path

from dotenv import load_dotenv
import boto3

ENV_PATH = Path(".env")

def load_env():
    load_dotenv(ENV_PATH, override=True)

def build_s3():
    endpoint = os.getenv("SCW_S3_ENDPOINT")
    region = os.getenv("SCW_S3_REGION")
    access = os.getenv("SCW_S3_ACCESS_KEY")
    secret = os.getenv("SCW_S3_SECRET_KEY")
    bucket = os.getenv("SCW_S3_BUCKET")
    prefix = os.getenv("SCW_S3_PREFIX").strip("/")
    s3 = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
    )
    return s3, bucket, prefix

def list_models(s3, bucket, prefix):
    base = f"{prefix}/"
    runs = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=base):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(base):]
            root = rel.split("/",1)[0]
            if root:
                runs.add(root)
    return sorted(runs)

def download_json(s3, bucket, key, tmp):
    loc = tmp / key.replace("/", "_")
    try:
        s3.download_file(bucket, key, str(loc))
        return json.load(loc.open())
    except:
        return None

def download_file(s3, bucket, key, tmp):
    loc = tmp / key.replace("/", "_")
    try:
        s3.download_file(bucket, key, str(loc))
        return loc
    except:
        return None

def open_image(path):
    sys = platform.system()
    p = str(path.resolve())
    if sys == "Linux":
        subprocess.run(["xdg-open", p])
    elif sys == "Darwin":
        subprocess.run(["open", p])
    elif sys == "Windows":
        subprocess.run(["cmd","/c","start",p])

def print_manifest(d):
    if not d:
        print("No manifest")
        return
    print("run_name:", d.get("run_name"))
    print("model_alias:", d.get("model_alias"))
    print("base_model:", d.get("base_model"))
    print("created_at:", d.get("created_at_utc"))
    hp = d.get("hyperparams", {})
    if hp:
        for k,v in hp.items():
            print(f"{k}: {v}")

def print_metrics(m):
    if not m:
        print("No metrics")
        return
    agg = m.get("aggregate", {})
    print("accuracy:", agg.get("eval_accuracy"))
    print("f1:", agg.get("eval_f1"))
    print("precision:", agg.get("eval_precision"))
    print("recall:", agg.get("eval_recall"))
    print("loss:", agg.get("eval_loss"))
    labels = m.get("labels", [])
    rpt = m.get("classification_report", {})
    for lbl in labels:
        r = rpt.get(lbl, {})
        print(
            lbl,
            r.get("precision"),
            r.get("recall"),
            r.get("f1-score"),
            r.get("support"),
        )

def inspect_model(s3, bucket, prefix, model):
    tmp = Path(tempfile.mkdtemp(prefix=f"bert_{model}_"))
    base = f"{prefix}/{model}"
    manifest = download_json(s3, bucket, f"{base}/manifest.json", tmp)
    metrics = download_json(s3, bucket, f"{base}/reports/metrics.json", tmp)
    print_manifest(manifest)
    print_metrics(metrics)
    curve = download_file(s3, bucket, f"{base}/reports/training_curves.png", tmp)
    cm = download_file(s3, bucket, f"{base}/reports/confusion_matrix.png", tmp)
    if curve or cm:
        x = input("Open charts? y/N: ").strip().lower()
        if x == "y":
            if curve: open_image(curve)
            if cm: open_image(cm)
            input()

def main():
    load_env()
    s3, bucket, prefix = build_s3()
    models = list_models(s3, bucket, prefix)
    for i,m in enumerate(models, start=1):
        print(f"{i}) {m}")
    sel = input("Select: ").strip()
    if not sel:
        return
    idx = int(sel)
    inspect_model(s3, bucket, prefix, models[idx-1])

if __name__ == "__main__":
    main()
