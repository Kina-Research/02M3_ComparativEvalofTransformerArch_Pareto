"""Dataset loading, preprocessing, and splitting.

Manuscript §3.2: Two datasets from Hugging Face.
  1. rasyosef/amharic-sentiment      – 3-class→2-class sentiment (clean_tweet)
  2. userdavek/amharic-summarization-eval-500 – article-summary pairs (500 rows)

NOTE: The manuscript says "~10,000 instances" and "3-class sentiment."
The actual rasyosef/amharic-sentiment dataset has 2,781 instances with 2 classes
(positive/negative). This is a genuine discrepancy between the manuscript and
available data. We document it transparently and use what the Hub provides.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict

from src.config import (
    SENTIMENT_DATASET, SUMMARIZATION_DATASET, SUMMARIZATION_TEST_FRACTION,
    DATA_RAW, DATA_PROCESSED, SPLITS_DIR, SEED
)


def _normalise_text(text: str) -> str:
    """NFC normalisation, URL removal, whitespace standardisation (Table 2)."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_sentiment(cache_dir: str | Path | None = None) -> DatasetDict:
    """Load and preprocess the Amharic sentiment dataset."""
    ds = load_dataset(
        SENTIMENT_DATASET["hf_id"],
        revision=SENTIMENT_DATASET["revision"],
        cache_dir=str(cache_dir or DATA_RAW),
    )
    def clean(example):
        example[SENTIMENT_DATASET["text_field"]] = _normalise_text(
            example[SENTIMENT_DATASET["text_field"]]
        )
        return example

    ds = ds.map(clean)

    # Deduplication (Table 2)
    for split in ds:
        texts_seen = set()
        keep_idx = []
        for i, ex in enumerate(ds[split]):
            t = ex[SENTIMENT_DATASET["text_field"]]
            if t and len(t) > 5 and t not in texts_seen:
                texts_seen.add(t)
                keep_idx.append(i)
        ds[split] = ds[split].select(keep_idx)

    return ds


def load_summarization(cache_dir: str | Path | None = None) -> DatasetDict:
    """Load and preprocess the Amharic summarization eval-500 dataset.

    The Hub dataset has a single 'test' split. The manuscript says 80/20
    train-validation, so we split it deterministically.
    """
    ds = load_dataset(
        SUMMARIZATION_DATASET["hf_id"],
        revision=SUMMARIZATION_DATASET["revision"],
        cache_dir=str(cache_dir or DATA_RAW),
    )

    full = ds["test"]  # only split available
    def clean(example):
        example[SUMMARIZATION_DATASET["text_field"]] = _normalise_text(
            example[SUMMARIZATION_DATASET["text_field"]]
        )
        example[SUMMARIZATION_DATASET["summary_field"]] = _normalise_text(
            example[SUMMARIZATION_DATASET["summary_field"]]
        )
        return example

    full = full.map(clean)

    # 80/20 split (manuscript Table 2)
    split = full.train_test_split(test_size=SUMMARIZATION_TEST_FRACTION, seed=SEED)
    return DatasetDict({"train": split["train"], "test": split["test"]})


def save_split_manifest(ds: DatasetDict, name: str) -> Path:
    """Save a reproducibility manifest: per-row SHA-256 of text, with split labels."""
    out = SPLITS_DIR / f"{name}_manifest.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    text_field = (
        SENTIMENT_DATASET["text_field"]
        if "sentiment" in name
        else SUMMARIZATION_DATASET["text_field"]
    )
    with open(out, "w", encoding="utf-8") as f:
        for split_name in ds:
            for i, row in enumerate(ds[split_name]):
                h = hashlib.sha256(row[text_field].encode("utf-8")).hexdigest()[:16]
                f.write(json.dumps({"split": split_name, "idx": i, "hash": h}) + "\n")
    return out


def dataset_summary(ds: DatasetDict, name: str) -> dict:
    """Return a JSON-serialisable summary of the dataset."""
    info = {"name": name, "splits": {}}
    for split_name in ds:
        info["splits"][split_name] = {
            "num_examples": len(ds[split_name]),
            "columns": ds[split_name].column_names,
        }
    return info

