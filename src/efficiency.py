"""Efficiency measurement: latency, throughput, peak RSS, and CodeCarbon.

Manuscript §4.2 – Pareto analysis and environmental impact.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
)

from src.config import MODELS, RESULTS_DIR, SENTIMENT_MAX_LEN, HPARAMS
from src.utils import set_seed, save_json, PeakRSS, carbon_tracker, count_parameters


# Amharic probe sentences for latency measurements
PROBE_SENTIMENT = "የኢትዮጵያ ዜና አገልግሎት ዛሬ ባወጣው ዘገባ መሰረት የሀገሪቱ ኢኮኖሚ በከፍተኛ ሁኔታ እያደገ ነው።"
PROBE_SUMMARIZATION = (
    "የኢትዮጵያ ዜና አገልግሎት ዛሬ ባወጣው ዘገባ መሰረት የሀገሪቱ ኢኮኖሚ በከፍተኛ ሁኔታ እያደገ ነው። "
    "በግብርና፣ በኢንዱስትሪ እና በአገልግሎት ዘርፎች የተመዘገበው እድገት ለሀገሪቱ ልማት ከፍተኛ አስተዋጽኦ አድርጓል። "
    "መንግስት የዲጂታል ኢኮኖሚን ለማጠናከር እና የቴክኖሎጂ መሰረተ ልማትን ለማስፋፋት የተለያዩ ፕሮጀክቶችን እያከናወነ ይገኛል።"
)


def _measure_latency(
    model,
    tokenizer,
    text: str,
    n_runs: int = 20,
    is_seq2seq: bool = False,
    is_causal: bool = False,
    max_new_tokens: int = 16,
    max_input_len: int = SENTIMENT_MAX_LEN,
) -> dict:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_input_len)
    # Warmup
    for _ in range(3):
        with torch.no_grad():
            if is_seq2seq:
                model.generate(**inputs, max_new_tokens=max_new_tokens)
            elif is_causal:
                model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            else:
                model(**inputs)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            if is_seq2seq:
                model.generate(**inputs, max_new_tokens=max_new_tokens)
            elif is_causal:
                model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            else:
                model(**inputs)
        times.append((time.perf_counter() - t0) * 1000)

    mean_ms = sum(times) / len(times)
    return {
        "mean_latency_ms": round(mean_ms, 2),
        "median_latency_ms": round(sorted(times)[len(times) // 2], 2),
        "min_latency_ms": round(min(times), 2),
        "max_latency_ms": round(max(times), 2),
        "throughput_samples_per_s": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def measure_efficiency(output_dir: Path | None = None) -> dict:
    """Measure sentiment and summarization inference latency, throughput, and peak RSS."""
    set_seed()
    output_dir = output_dir or RESULTS_DIR / "efficiency"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    gen_tokens = HPARAMS["generation"]["max_new_tokens"]

    # --- mBERT (Encoder-only) ---
    cfg = MODELS["encoder_only"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    with PeakRSS() as mem:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg["hf_id"], revision=cfg["revision"], num_labels=2
        )
        model.eval()
        sent_lat = _measure_latency(model, tokenizer, PROBE_SENTIMENT)
    results["encoder_only"] = {
        "model": cfg["label"],
        "hf_id": cfg["hf_id"],
        "params": count_parameters(model),
        "peak_rss_gb": round(mem.peak, 3),
        **sent_lat,
    }
    del model

    # --- BLOOMZ (Decoder-only) ---
    cfg = MODELS["decoder_only"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    with PeakRSS() as mem:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["hf_id"], revision=cfg["revision"], torch_dtype=torch.float32
        )
        model.eval()
        sent_prompt = f"Classify the sentiment of the following Amharic text as positive or negative.\nText: {PROBE_SENTIMENT}\nSentiment:"
        sent_lat = _measure_latency(
            model, tokenizer, sent_prompt, is_causal=True, max_new_tokens=5
        )
        summ_prompt = f"Summarize the following Amharic text.\nText: {PROBE_SUMMARIZATION}\nSummary:"
        summ_lat = _measure_latency(
            model, tokenizer, summ_prompt, n_runs=10, is_causal=True,
            max_new_tokens=gen_tokens, max_input_len=512
        )
    results["decoder_only"] = {
        "model": cfg["label"],
        "hf_id": cfg["hf_id"],
        "params": count_parameters(model),
        "peak_rss_gb": round(mem.peak, 3),
        **sent_lat,
        "summarization_latency": summ_lat,
    }
    del model

    # --- mT5 (Encoder-decoder) ---
    cfg = MODELS["encoder_decoder"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    with PeakRSS() as mem:
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
        model.eval()
        sent_lat = _measure_latency(
            model, tokenizer, f"classify: {PROBE_SENTIMENT}", is_seq2seq=True, max_new_tokens=16
        )
        summ_lat = _measure_latency(
            model, tokenizer, f"summarize: {PROBE_SUMMARIZATION}", n_runs=10,
            is_seq2seq=True, max_new_tokens=gen_tokens, max_input_len=512
        )
    results["encoder_decoder"] = {
        "model": cfg["label"],
        "hf_id": cfg["hf_id"],
        "params": count_parameters(model),
        "peak_rss_gb": round(mem.peak, 3),
        **sent_lat,
        "summarization_latency": summ_lat,
    }
    del model

    save_json(results, output_dir / "efficiency_comparison.json")
    return results


def run_codecarbon_benchmark(n_runs: int = 30) -> dict:
    """Measure CodeCarbon energy and emissions for a standardized inference workload across all 3 paradigms."""
    set_seed()
    cc_results = {}

    # 1. Encoder-only (mBERT)
    cfg = MODELS["encoder_only"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["hf_id"], revision=cfg["revision"], num_labels=2
    )
    model.eval()
    inp = tokenizer(PROBE_SENTIMENT, return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
    with carbon_tracker("encoder_only_inference") as cc:
        for _ in range(n_runs):
            with torch.no_grad():
                model(**inp)
    cc_results["encoder_only"] = cc
    del model

    # 2. Decoder-only (BLOOMZ)
    cfg = MODELS["decoder_only"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], revision=cfg["revision"], torch_dtype=torch.float32
    )
    model.eval()
    inp = tokenizer(PROBE_SENTIMENT, return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
    with carbon_tracker("decoder_only_inference") as cc:
        for _ in range(n_runs):
            with torch.no_grad():
                model.generate(**inp, max_new_tokens=16, pad_token_id=tokenizer.pad_token_id)
    cc_results["decoder_only"] = cc
    del model

    # 3. Encoder-decoder (mT5)
    cfg = MODELS["encoder_decoder"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model.eval()
    inp = tokenizer(f"classify: {PROBE_SENTIMENT}", return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
    with carbon_tracker("encoder_decoder_inference") as cc:
        for _ in range(n_runs):
            with torch.no_grad():
                model.generate(**inp, max_new_tokens=16)
    cc_results["encoder_decoder"] = cc
    del model

    save_json(cc_results, RESULTS_DIR / "efficiency" / "codecarbon_comparison.json")
    return cc_results
