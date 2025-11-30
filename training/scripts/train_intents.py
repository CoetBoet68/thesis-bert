#!/usr/bin/env python3
import os
import sys
import json
import math
import itertools
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import boto3
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

ENV_PATH = Path(".env")

LABELS = [
    "jira_context",
    "jira_action",
    "github_context",
    "github_action",
    "calendar_context",
    "calendar_action",
    "historical_context",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

MODEL_CHOICES = {
    "tiny": "prajjwal1/bert-tiny",
    "small": "prajjwal1/bert-small",
    "medium": "prajjwal1/bert-medium",
    "large": "bert-base-uncased",
}

TRAINED_ROOT = Path("trained_models")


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


def load_training_data():
    conn = connect_pg()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT text, label FROM bert_training")
            rows = cur.fetchall()
    finally:
        conn.close()
    if not rows:
        print("No rows in bert_training")
        sys.exit(1)
    df = pd.DataFrame(rows)
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    before = len(df)
    df = df[df["label"].isin(LABELS)].copy()
    after = len(df)
    if after == 0:
        print("All rows have unknown labels")
        sys.exit(1)
    if after < before:
        print(f"Dropped {before - after} rows with unknown labels")
    df["labels"] = df["label"].map(LABEL2ID).astype("int64")
    return df


def build_s3_client():
    endpoint = os.getenv("SCW_S3_ENDPOINT")
    region = os.getenv("SCW_S3_REGION")
    access = os.getenv("SCW_S3_ACCESS_KEY")
    secret = os.getenv("SCW_S3_SECRET_KEY")
    if not all([endpoint, region, access, secret]):
        print("Missing Scaleway S3 env vars")
        return None
    session = boto3.session.Session()
    s3 = session.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
    )
    return s3


def upload_run_to_s3(run_dir: Path, run_name: str):
    s3 = build_s3_client()
    if s3 is None:
        return
    bucket = os.getenv("SCW_S3_BUCKET")
    prefix = os.getenv("SCW_S3_PREFIX").strip("/")
    if not bucket:
        print("Missing SCW_S3_BUCKET")
        return
    base = f"{prefix}/{run_name}".strip("/")
    for root, _, files in os.walk(run_dir):
        for f in files:
            p = Path(root) / f
            rel = p.relative_to(run_dir)
            key = f"{base}/{rel.as_posix()}"
            s3.upload_file(str(p), bucket, key)
    print("Uploaded to S3")


def prompt_choice(prompt, choices, default):
    opts = "/".join(choices.keys())
    while True:
        val = input(f"{prompt} [{opts}] (default {default}): ").strip().lower()
        if not val:
            val = default
        if val in choices:
            return val, choices[val]
        print("Invalid choice")


def prompt_int(prompt, default, hint=""):
    while True:
        sfx = f" ({hint})" if hint else ""
        val = input(f"{prompt} (default {default}){sfx}: ").strip()
        if not val:
            return default
        try:
            v = int(val)
            if v <= 0:
                print("Must be positive")
                continue
            return v
        except ValueError:
            print("Enter integer")


def prompt_float(prompt, default, hint=""):
    while True:
        sfx = f" ({hint})" if hint else ""
        val = input(f"{prompt} (default {default}){sfx}: ").strip()
        if not val:
            return default
        try:
            v = float(val)
            if v <= 0:
                print("Must be positive")
                continue
            return v
        except ValueError:
            print("Enter number")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "eval_accuracy": acc,
        "eval_precision": precision,
        "eval_recall": recall,
        "eval_f1": f1,
    }


def plot_curves(log_history, out_png: Path):
    train_ep, train_loss, eval_ep, eval_loss, eval_f1 = [], [], [], [], []
    for rec in log_history:
        if "loss" in rec and "epoch" in rec:
            train_ep.append(rec["epoch"])
            train_loss.append(rec["loss"])
        if "eval_loss" in rec and "epoch" in rec:
            eval_ep.append(rec["epoch"])
            eval_loss.append(rec["eval_loss"])
        if "eval_f1" in rec and "epoch" in rec:
            eval_f1.append((rec["epoch"], rec["eval_f1"]))
    plt.figure(figsize=(8, 5))
    if train_ep:
        plt.plot(train_ep, train_loss, label="train_loss")
    if eval_ep:
        plt.plot(eval_ep, eval_loss, label="eval_loss")
    if eval_f1:
        xs, ys = zip(*eval_f1)
        plt.plot(xs, ys, label="eval_f1")
    plt.xlabel("epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_confusion(cm, labels, out_png: Path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.colorbar()
    tick = np.arange(len(labels))
    plt.xticks(tick, labels, rotation=45, ha="right")
    plt.yticks(tick, labels)
    thresh = cm.max() / 2.0 if cm.size else 0.5
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > thresh else "black",
            fontsize=8,
        )
    plt.ylabel("true")
    plt.xlabel("predicted")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main():
    load_env()
    df = load_training_data()
    alias, model_name = prompt_choice("Base model", MODEL_CHOICES, "small")
    epochs = prompt_int("Num epochs", 5, "2-10")
    batch_size = prompt_int("Batch size", 16, "8-32")
    lr = prompt_float("Learning rate", 2e-5, "1e-5-5e-5")
    wd = prompt_float("Weight decay", 0.01, "0-0.1")
    max_len = prompt_int("Max seq length", 192, "128-256")

    TRAINED_ROOT.mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_name = f"{alias}_{ts}"
    run_dir = TRAINED_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    stratify = df["labels"] if df["labels"].value_counts().min() >= 2 else None
    train_df, test_df = train_test_split(
        df[["text", "labels"]],
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_ds = Dataset.from_pandas(test_df.reset_index(drop=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=max_len)

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=["text"])

    for col in list(train_ds.features):
        if col.startswith("__index_level_0__"):
            train_ds = train_ds.remove_columns(col)
            test_ds = test_ds.remove_columns(col)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    collator = DataCollatorWithPadding(tokenizer=tok)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "hf_outputs"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=wd,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        logging_steps=20,
        report_to=[],
        fp16=False,
        bf16=False,
        save_total_limit=2,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    eval_metrics = trainer.evaluate()
    pred = trainer.predict(test_ds)
    y_true = pred.label_ids
    y_pred = pred.predictions.argmax(-1)
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABELS,
        digits=4,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred)

    reports_dir = run_dir / "reports"
    reports_dir.mkdir(exist_ok=True)

    with (reports_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "aggregate": eval_metrics,
                "classification_report": report,
                "labels": LABELS,
            },
            f,
            indent=2,
        )

    rows = []
    for lbl in LABELS:
        stats = report.get(lbl, {})
        rows.append(
            {
                "label": lbl,
                "precision": stats.get("precision", 0.0),
                "recall": stats.get("recall", 0.0),
                "f1": stats.get("f1-score", 0.0),
                "support": stats.get("support", 0),
            }
        )
    pd.DataFrame(rows).to_csv(reports_dir / "per_label_metrics.csv", index=False)

    plot_curves(trainer.state.log_history, reports_dir / "training_curves.png")
    plot_confusion(cm, LABELS, reports_dir / "confusion_matrix.png")

    model.save_pretrained(run_dir)
    tok.save_pretrained(run_dir)
    with (run_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "labels": LABELS,
                "label2id": {k: int(v) for k, v in LABEL2ID.items()},
                "id2label": {int(k): v for k, v in ID2LABEL.items()},
            },
            f,
            indent=2,
        )

    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": run_name,
                "model_alias": alias,
                "base_model": model_name,
                "created_at_utc": ts,
                "hyperparams": {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": lr,
                    "weight_decay": wd,
                    "max_length": max_len,
                },
                "labels": LABELS,
            },
            f,
            indent=2,
        )

    upload_run_to_s3(run_dir, run_name)
    print("Done")


if __name__ == "__main__":
    main()
