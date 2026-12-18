"""Summarization training and evaluation for decoder-only (BLOOMZ) and encoder-decoder (mT5).

Manuscript §4.1 – Abstractive summarization (NLG).
Metrics: ROUGE-L, sacreBLEU, BERTScore F1.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from datasets import DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    DataCollatorWithPadding,
    DataCollatorForLanguageModeling,
)

from src.config import (
    MODELS, SUMMARIZATION_DATASET, HPARAMS, SEED, CHECKPOINT_DIR, RESULTS_DIR,
    BERTSCORE_MODEL, LORA,
)
from src.utils import set_seed, save_json, count_parameters, PeakRSS


def _compute_generation_metrics(preds: list[str], refs: list[str]) -> dict:
    import evaluate
    import sacrebleu

    rouge = evaluate.load("rouge")
    rouge_result = rouge.compute(predictions=preds, references=refs)

    bleu = sacrebleu.corpus_bleu(preds, [refs])

    # BERTScore with XLM-R (Amharic-aware)
    from bert_score import score as bert_score_fn
    P, R, F1 = bert_score_fn(
        preds, refs,
        model_type=BERTSCORE_MODEL["hf_id"],
        num_layers=BERTSCORE_MODEL["num_layers"],
        verbose=False,
    )

    return {
        "rouge1": float(rouge_result.get("rouge1", 0.0)),
        "rouge2": float(rouge_result.get("rouge2", 0.0)),
        "rougeL": float(rouge_result.get("rougeL", 0.0)),
        "sacrebleu": float(bleu.score),
        "bertscore_precision": float(P.mean()),
        "bertscore_recall": float(R.mean()),
        "bertscore_f1": float(F1.mean()),
    }


# ---------------------------------------------------------------------------
# mT5 Summarization
# ---------------------------------------------------------------------------

def train_mt5_summarization(ds: DatasetDict, output_dir: Path | None = None) -> dict:
    set_seed()
    cfg = MODELS["encoder_decoder"]
    hp = HPARAMS["mt5_summarization"]
    output_dir = output_dir or CHECKPOINT_DIR / "mt5_summarization"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"])

    text_col = SUMMARIZATION_DATASET["text_field"]
    summ_col = SUMMARIZATION_DATASET["summary_field"]

    def tokenize_fn(batch):
        inputs = tokenizer(
            [f"summarize: {t}" for t in batch[text_col]],
            text_target=batch[summ_col],
            max_length=hp["max_source_len"],
            truncation=True,
            padding=False,
        )
        return inputs

    tok_ds = ds.map(tokenize_fn, batched=True, remove_columns=ds["train"].column_names)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        learning_rate=hp["lr"],
        seed=SEED, fp16=False,
        logging_steps=20, save_strategy="epoch", save_total_limit=1,
        report_to="none",
    )
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    with PeakRSS() as mem:
        t0 = time.time()
        trainer = Trainer(model=model, args=args, train_dataset=tok_ds["train"], data_collator=collator)
        trainer.train()
        wall = time.time() - t0

    # Evaluation
    model.eval()
    gen_hp = HPARAMS["generation"]
    preds_text, refs_text = [], []
    for ex in ds["test"]:
        inp = tokenizer(f"summarize: {ex[text_col]}", return_tensors="pt", truncation=True, max_length=hp["max_source_len"])
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=gen_hp["max_new_tokens"],
                                 num_beams=gen_hp["num_beams"], no_repeat_ngram_size=gen_hp["no_repeat_ngram_size"])
        preds_text.append(tokenizer.decode(out[0], skip_special_tokens=True))
        refs_text.append(ex[summ_col])

    metrics = _compute_generation_metrics(preds_text, refs_text)
    result = {
        "model": cfg["label"], "hf_id": cfg["hf_id"], "task": "summarization",
        "params": count_parameters(model),
        "training_wall_s": round(wall, 2), "peak_rss_gb": round(mem.peak, 3),
        "metrics": metrics,
        "sample_predictions": [{"pred": p, "ref": r} for p, r in zip(preds_text[:5], refs_text[:5])],
    }
    save_json(result, RESULTS_DIR / "summarization" / "mt5_summarization.json")
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    return result


# ---------------------------------------------------------------------------
# BLOOMZ Summarization (LoRA)
# ---------------------------------------------------------------------------

def train_bloomz_summarization(ds: DatasetDict, output_dir: Path | None = None) -> dict:
    set_seed()
    cfg = MODELS["decoder_only"]
    hp = HPARAMS["bloomz_summarization"]
    output_dir = output_dir or CHECKPOINT_DIR / "bloomz_summarization"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"], torch_dtype=torch.float32)

    from peft import get_peft_model, LoraConfig, TaskType
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
        target_modules=["query_key_value"],
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    text_col = SUMMARIZATION_DATASET["text_field"]
    summ_col = SUMMARIZATION_DATASET["summary_field"]

    def format_fn(example):
        example["formatted"] = f"Summarize the following Amharic text.\nText: {example[text_col]}\nSummary: {example[summ_col]}"
        example["prompt"] = f"Summarize the following Amharic text.\nText: {example[text_col]}\nSummary:"
        return example

    fmt_ds = ds.map(format_fn)

    def tokenize_fn(batch):
        return tokenizer(batch["formatted"], truncation=True, max_length=hp["max_source_len"], padding=False)

    tok_ds = fmt_ds.map(tokenize_fn, batched=True, remove_columns=fmt_ds["train"].column_names)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        gradient_accumulation_steps=hp["grad_accum"],
        learning_rate=hp["lr"],
        seed=SEED, fp16=False,
        logging_steps=5, save_strategy="epoch", save_total_limit=1,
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

    # Evaluation
    model.eval()
    gen_hp = HPARAMS["generation"]
    preds_text, refs_text = [], []
    for ex in fmt_ds["test"]:
        inp = tokenizer(ex["prompt"], return_tensors="pt", truncation=True, max_length=hp["max_source_len"])
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=gen_hp["max_new_tokens"],
                                 pad_token_id=tokenizer.pad_token_id,
                                 num_beams=gen_hp["num_beams"],
                                 no_repeat_ngram_size=gen_hp["no_repeat_ngram_size"])
        decoded = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        preds_text.append(decoded)
        refs_text.append(ex[SUMMARIZATION_DATASET["summary_field"]])

    metrics = _compute_generation_metrics(preds_text, refs_text)
    result = {
        "model": cfg["label"], "hf_id": cfg["hf_id"], "task": "summarization",
        "params": count_parameters(model),
        "training_wall_s": round(wall, 2), "peak_rss_gb": round(mem.peak, 3),
        "metrics": metrics,
        "sample_predictions": [{"pred": p, "ref": r} for p, r in zip(preds_text[:5], refs_text[:5])],
    }
    save_json(result, RESULTS_DIR / "summarization" / "bloomz_summarization.json")
    model.save_pretrained(str(output_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(output_dir / "lora_adapter"))
    return result

