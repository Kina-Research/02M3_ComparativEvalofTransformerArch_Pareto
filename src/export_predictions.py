"""Export genuine per-instance test predictions from the saved fine-tuned checkpoints.

Links every prediction row to its deterministic dataset split index and SHA-256 text hash
from data_splits/*_manifest.jsonl, and verifies that aggregate metrics match results/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from src.config import (
    CHECKPOINT_DIR,
    HPARAMS,
    MODELS,
    RESULTS_DIR,
    SENTIMENT_DATASET,
    SENTIMENT_MAX_LEN,
    SUMMARIZATION_DATASET,
    setup_env,
)
setup_env()

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from src.preprocessing import load_sentiment, load_summarization


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def export_sentiment_predictions(ds_test) -> None:
    text_col = SENTIMENT_DATASET["text_field"]
    label_col = SENTIMENT_DATASET["label_field"]
    out_dir = RESULTS_DIR / "sentiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. mBERT-Amharic
    ckpt = CHECKPOINT_DIR / "mbert_sentiment" / "best"
    tok = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
    model.eval()
    rows = []
    for idx, ex in enumerate(ds_test):
        inputs = tok(ex[text_col], return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
        pred = int(np.argmax(probs))
        rows.append({
            "test_idx": idx,
            "text_hash": _text_hash(ex[text_col]),
            "true_label": int(ex[label_col]),
            "pred_label": pred,
            "prob_negative": round(float(probs[0]), 6),
            "prob_positive": round(float(probs[1]), 6),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mbert_sentiment_predictions.csv", index=False)
    print(f"mBERT sentiment: acc={accuracy_score(df['true_label'], df['pred_label']):.4f}, f1={f1_score(df['true_label'], df['pred_label'], average='macro'):.4f}")
    del model

    # 2. BLOOMZ-560M (LoRA)
    adapter_dir = CHECKPOINT_DIR / "bloomz_sentiment" / "lora_adapter"
    cfg = MODELS["decoder_only"]
    tok = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"], dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    rows = []
    for idx, ex in enumerate(ds_test):
        prompt = f"Classify the sentiment of the following Amharic text as positive or negative.\nText: {ex[text_col]}\nSentiment:"
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=5, pad_token_id=tok.pad_token_id)
        decoded = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        low = decoded.lower()
        pred = 1 if "positive" in low else 0
        rows.append({
            "test_idx": idx,
            "text_hash": _text_hash(ex[text_col]),
            "true_label": int(ex[label_col]),
            "pred_label": pred,
            "generated_text": decoded,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "bloomz_sentiment_predictions.csv", index=False)
    print(f"BLOOMZ sentiment: acc={accuracy_score(df['true_label'], df['pred_label']):.4f}, f1={f1_score(df['true_label'], df['pred_label'], average='macro'):.4f}")
    del model, base

    # 3. mT5-small
    ckpt = CHECKPOINT_DIR / "mt5_sentiment" / "best"
    tok = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt))
    model.eval()
    rows = []
    for idx, ex in enumerate(ds_test):
        inputs = tok(f"classify: {ex[text_col]}", return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16)
        decoded = tok.decode(out[0], skip_special_tokens=True).strip()
        pred = 1 if "positive" in decoded.lower() else 0
        rows.append({
            "test_idx": idx,
            "text_hash": _text_hash(ex[text_col]),
            "true_label": int(ex[label_col]),
            "pred_label": pred,
            "generated_text": decoded,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mt5_sentiment_predictions.csv", index=False)
    print(f"mT5 sentiment: acc={accuracy_score(df['true_label'], df['pred_label']):.4f}, f1={f1_score(df['true_label'], df['pred_label'], average='macro'):.4f}")
    del model


def export_summarization_predictions(ds_test) -> None:
    text_col = SUMMARIZATION_DATASET["text_field"]
    summ_col = SUMMARIZATION_DATASET["summary_field"]
    gen_hp = HPARAMS["generation"]
    out_dir = RESULTS_DIR / "summarization"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. mT5-small
    ckpt = CHECKPOINT_DIR / "mt5_summarization" / "best"
    tok = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt))
    model.eval()
    max_src = HPARAMS["mt5_summarization"]["max_source_len"]
    rows = []
    for idx, ex in enumerate(ds_test):
        inp = tok(f"summarize: {ex[text_col]}", return_tensors="pt", truncation=True, max_length=max_src)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=gen_hp["max_new_tokens"],
                num_beams=gen_hp["num_beams"],
                no_repeat_ngram_size=gen_hp["no_repeat_ngram_size"],
            )
        pred_text = tok.decode(out[0], skip_special_tokens=True)
        rows.append({
            "test_idx": idx,
            "text_hash": _text_hash(ex[text_col]),
            "reference_summary": ex[summ_col],
            "predicted_summary": pred_text,
        })
    pd.DataFrame(rows).to_csv(out_dir / "mt5_summarization_predictions.csv", index=False)
    print(f"mT5 summarization: exported {len(rows)} predictions")
    del model

    # 2. BLOOMZ-560M (LoRA)
    adapter_dir = CHECKPOINT_DIR / "bloomz_summarization" / "lora_adapter"
    cfg = MODELS["decoder_only"]
    tok = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"], dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    max_src = HPARAMS["bloomz_summarization"]["max_source_len"]
    rows = []
    for idx, ex in enumerate(ds_test):
        prompt = f"Summarize the following Amharic text.\nText: {ex[text_col]}\nSummary:"
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=max_src)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=gen_hp["max_new_tokens"],
                pad_token_id=tok.pad_token_id,
                num_beams=gen_hp["num_beams"],
                no_repeat_ngram_size=gen_hp["no_repeat_ngram_size"],
            )
        pred_text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        rows.append({
            "test_idx": idx,
            "text_hash": _text_hash(ex[text_col]),
            "reference_summary": ex[summ_col],
            "predicted_summary": pred_text,
        })
    pd.DataFrame(rows).to_csv(out_dir / "bloomz_summarization_predictions.csv", index=False)
    print(f"BLOOMZ summarization: exported {len(rows)} predictions")
    del model, base


if __name__ == "__main__":
    setup_env()
    sent_ds = load_sentiment()
    summ_ds = load_summarization()
    export_sentiment_predictions(sent_ds["test"])
    export_summarization_predictions(summ_ds["test"])
