"""Sentiment analysis: tokenisation, training, and evaluation for all three architectures.

Manuscript §4.1 – Sentiment classification (NLU).
- Encoder-only (mBERT):  standard sequence classification head.
- Decoder-only (BLOOMZ): text-to-text via LoRA + verbaliser prompt.
- Encoder-decoder (mT5): text-to-text via "classify:" prefix.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from datasets import DatasetDict
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    DataCollatorForSeq2Seq,
    DataCollatorForLanguageModeling,
)

from src.config import MODELS, SENTIMENT_DATASET, SENTIMENT_MAX_LEN, HPARAMS, SEED, CHECKPOINT_DIR, RESULTS_DIR
from src.utils import set_seed, save_json, count_parameters, PeakRSS


# ---------------------------------------------------------------------------
# mBERT encoder-only
# ---------------------------------------------------------------------------

def _tokenize_mbert(ds: DatasetDict, tokenizer):
    def tok(batch):
        return tokenizer(
            batch[SENTIMENT_DATASET["text_field"]],
            truncation=True,
            padding=False,
            max_length=SENTIMENT_MAX_LEN,
        )
    return ds.map(tok, batched=True, remove_columns=[SENTIMENT_DATASET["text_field"]])


def train_mbert_sentiment(ds: DatasetDict, output_dir: Path | None = None) -> dict:
    set_seed()
    cfg = MODELS["encoder_only"]
    hp = HPARAMS["mbert_sentiment"]
    output_dir = output_dir or CHECKPOINT_DIR / "mbert_sentiment"

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["hf_id"], revision=cfg["revision"], num_labels=2
    )

    tok_ds = _tokenize_mbert(ds, tokenizer)
    tok_ds = tok_ds.rename_column(SENTIMENT_DATASET["label_field"], "labels")

    collator = DataCollatorWithPadding(tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        per_device_eval_batch_size=hp["batch_size"],
        learning_rate=hp["lr"],
        weight_decay=hp["weight_decay"],
        warmup_ratio=hp["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=SEED,
        fp16=False,
        logging_steps=20,
        report_to="none",
    )

    with PeakRSS() as mem:
        t0 = time.time()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tok_ds.get("train"),
            eval_dataset=tok_ds.get("dev") or tok_ds.get("test"),
            data_collator=collator,
            compute_metrics=compute_metrics,
        )
        trainer.train()
        wall = time.time() - t0

    dev_split = tok_ds.get("dev")
    test_split = tok_ds.get("test") or dev_split
    dev_result = trainer.evaluate(dev_split) if dev_split is not None else {}
    preds_out = trainer.predict(test_split)
    preds = np.argmax(preds_out.predictions, axis=-1)
    labels = preds_out.label_ids
    test_acc = float(accuracy_score(labels, preds))
    test_f1 = float(f1_score(labels, preds, average="macro"))
    report = classification_report(labels, preds, target_names=SENTIMENT_DATASET["labels"], output_dict=True)

    result = {
        "model": cfg["label"],
        "hf_id": cfg["hf_id"],
        "task": "sentiment",
        "eval_split": "test",
        "params": count_parameters(model),
        "training_wall_s": round(wall, 2),
        "peak_rss_gb": round(mem.peak, 3),
        "accuracy": test_acc,
        "macro_f1": test_f1,
        "dev_metrics": dev_result,
        "classification_report": report,
    }
    save_json(result, RESULTS_DIR / "sentiment" / "mbert_sentiment.json")
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    return result


# ---------------------------------------------------------------------------
# BLOOMZ decoder-only (LoRA, verbaliser)
# ---------------------------------------------------------------------------

BLOOMZ_LABELS = {"negative": 0, "positive": 1}
BLOOMZ_VERBALISER = {0: "negative", 1: "positive"}

def _format_bloomz_sentiment(example):
    """Format as instruction for causal LM."""
    text = example[SENTIMENT_DATASET["text_field"]]
    label_str = BLOOMZ_VERBALISER[example[SENTIMENT_DATASET["label_field"]]]
    example["formatted"] = f"Classify the sentiment of the following Amharic text as positive or negative.\nText: {text}\nSentiment: {label_str}"
    example["prompt"] = f"Classify the sentiment of the following Amharic text as positive or negative.\nText: {text}\nSentiment:"
    return example


def train_bloomz_sentiment(ds: DatasetDict, output_dir: Path | None = None) -> dict:
    set_seed()
    cfg = MODELS["decoder_only"]
    hp = HPARAMS["bloomz_sentiment"]
    output_dir = output_dir or CHECKPOINT_DIR / "bloomz_sentiment"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], revision=cfg["revision"],
        torch_dtype=torch.float32,
    )

    # LoRA (manuscript Table 5)
    from peft import get_peft_model, LoraConfig, TaskType
    from src.config import LORA
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
        target_modules=["query_key_value"],
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    fmt_ds = ds.map(_format_bloomz_sentiment)

    def tokenize_fn(batch):
        return tokenizer(batch["formatted"], truncation=True, max_length=SENTIMENT_MAX_LEN, padding=False)

    tok_ds = fmt_ds.map(tokenize_fn, batched=True, remove_columns=fmt_ds["train"].column_names)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        learning_rate=hp["lr"],
        seed=SEED,
        fp16=False,
        logging_steps=20,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        gradient_checkpointing=torch.cuda.is_available(),
    )

    with PeakRSS() as mem:
        t0 = time.time()
        trainer = Trainer(
            model=model, args=args,
            train_dataset=tok_ds["train"],
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        trainer.train()
        wall = time.time() - t0

    # Inference on test split
    model.eval()
    eval_split = ds.get("test") or ds.get("dev")
    eval_fmt = eval_split.map(_format_bloomz_sentiment)
    preds, labels = [], []
    unparsed = 0
    for ex in eval_fmt:
        inputs = tokenizer(ex["prompt"], return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=5, pad_token_id=tokenizer.pad_token_id)
        decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
        if "positive" in decoded:
            pred = 1
        elif "negative" in decoded:
            pred = 0
        else:
            pred = 0
            unparsed += 1
        preds.append(pred)
        labels.append(ex[SENTIMENT_DATASET["label_field"]])

    acc = float(accuracy_score(labels, preds))
    f1 = float(f1_score(labels, preds, average="macro"))
    report = classification_report(labels, preds, target_names=SENTIMENT_DATASET["labels"], output_dict=True)

    result = {
        "model": cfg["label"],
        "hf_id": cfg["hf_id"],
        "task": "sentiment",
        "eval_split": "test",
        "params": count_parameters(model),
        "training_wall_s": round(wall, 2),
        "peak_rss_gb": round(mem.peak, 3),
        "accuracy": acc,
        "macro_f1": f1,
        "unparsed_outputs": unparsed,
        "classification_report": report,
    }
    save_json(result, RESULTS_DIR / "sentiment" / "bloomz_sentiment.json")
    model.save_pretrained(str(output_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(output_dir / "lora_adapter"))
    return result


# ---------------------------------------------------------------------------
# mT5 encoder-decoder
# ---------------------------------------------------------------------------

def _format_mt5_sentiment(example):
    text = example[SENTIMENT_DATASET["text_field"]]
    label_str = BLOOMZ_VERBALISER[example[SENTIMENT_DATASET["label_field"]]]
    example["input_text"] = f"classify: {text}"
    example["target_text"] = label_str
    return example


def train_mt5_sentiment(ds: DatasetDict, output_dir: Path | None = None) -> dict:
    set_seed()
    cfg = MODELS["encoder_decoder"]
    hp = HPARAMS["mt5_sentiment"]
    output_dir = output_dir or CHECKPOINT_DIR / "mt5_sentiment"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"])

    fmt_ds = ds.map(_format_mt5_sentiment)

    def tokenize_fn(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            text_target=batch["target_text"],
            max_length=SENTIMENT_MAX_LEN,
            truncation=True,
            padding=False,
        )
        return model_inputs

    tok_ds = fmt_ds.map(tokenize_fn, batched=True, remove_columns=fmt_ds["train"].column_names)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        per_device_eval_batch_size=hp["batch_size"],
        learning_rate=hp["lr"],
        seed=SEED,
        fp16=False,
        logging_steps=20,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    with PeakRSS() as mem:
        t0 = time.time()
        trainer = Trainer(
            model=model, args=args,
            train_dataset=tok_ds["train"],
            data_collator=collator,
        )
        trainer.train()
        wall = time.time() - t0

    # Inference on test split
    model.eval()
    eval_split = ds.get("test") or ds.get("dev")
    eval_fmt = eval_split.map(_format_mt5_sentiment)
    preds, labels_list = [], []
    unparsed = 0
    for ex in eval_fmt:
        inputs = tokenizer(ex["input_text"], return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16)
        decoded = tokenizer.decode(out[0], skip_special_tokens=True).strip().lower()
        if "positive" in decoded:
            pred = 1
        elif "negative" in decoded:
            pred = 0
        else:
            pred = 0
            unparsed += 1
        preds.append(pred)
        labels_list.append(ex[SENTIMENT_DATASET["label_field"]])

    acc = float(accuracy_score(labels_list, preds))
    f1 = float(f1_score(labels_list, preds, average="macro"))
    report = classification_report(labels_list, preds, target_names=SENTIMENT_DATASET["labels"], output_dict=True)

    result = {
        "model": cfg["label"],
        "hf_id": cfg["hf_id"],
        "task": "sentiment",
        "eval_split": "test",
        "params": count_parameters(model),
        "training_wall_s": round(wall, 2),
        "peak_rss_gb": round(mem.peak, 3),
        "accuracy": acc,
        "macro_f1": f1,
        "unparsed_outputs": unparsed,
        "classification_report": report,
    }
    save_json(result, RESULTS_DIR / "sentiment" / "mt5_sentiment.json")
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    return result

