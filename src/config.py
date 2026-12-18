"""Central configuration for the reconstruction study.

All Hugging Face identifiers are pinned to the exact commit (revision) that was
verified and downloaded on 2026-10-30, so that every run is reproducible.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = REPO_ROOT / "datasets" / "raw"            # local cache only, git-ignored (no redistribution)
DATA_PROCESSED = REPO_ROOT / "datasets" / "processed"  # local cache only, git-ignored
SPLITS_DIR = REPO_ROOT / "data_splits"               # committed: split membership + text hashes
RESULTS_DIR = REPO_ROOT / "results"
LOGS_DIR = REPO_ROOT / "logs"
CODECARBON_DIR = LOGS_DIR / "codecarbon"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"           # git-ignored except adapters/README
LORA_DIR = REPO_ROOT / "lora"
TEMPLATES_DIR = REPO_ROOT / "bias_robustness" / "templates"

SEED = 42

# --------------------------------------------------------------------------------------
# Datasets (verified on the Hugging Face Hub, 2026-10-30)
# --------------------------------------------------------------------------------------
SENTIMENT_DATASET = {
    "hf_id": "rasyosef/amharic-sentiment",
    "revision": "543f0ad33013b494eb1af569a525b0c8ba71e071",
    "text_field": "clean_tweet",
    "label_field": "label",
    "labels": ["negative", "positive"],
    "upstream": "https://github.com/liyaSileshi/amharic-sentiment-analysis",
    "license": "not declared on the Hub card or upstream repository",
}
SUMMARIZATION_DATASET = {
    "hf_id": "userdavek/amharic-summarization-eval-500",
    "revision": "c70a1aad3210fdcb1f759cba203c485496b22f18",
    "text_field": "extractive_text",
    "summary_field": "summary",
    "license": "not declared on the Hub card",
}
SUMMARIZATION_TEST_FRACTION = 0.20   # 80/20 split, as described in manuscript Table 2

# --------------------------------------------------------------------------------------
# Models (verified on the Hugging Face Hub, 2026-10-30)
# --------------------------------------------------------------------------------------
MODELS = {
    "encoder_only": {
        "label": "mBERT-Amharic",
        "hf_id": "Davlan/bert-base-multilingual-cased-finetuned-amharic",
        "revision": "90283498970edd0fe6af2f094f5f25d61e525ebd",
    },
    "decoder_only": {
        "label": "BLOOMZ-560M",
        "hf_id": "bigscience/bloomz-560m",
        "revision": "a2845d7e13dd12efae154a9f1c63fcc2e0cc4b05",
    },
    "encoder_decoder": {
        "label": "mT5-small",
        "hf_id": "google/mt5-small",
        "revision": "73fb5dbe4756edadc8fbe8c769b0a109493acf7a",
    },
}

# Multilingual model used only to compute BERTScore. XLM-R includes Amharic in its
# pre-training data; plain mBERT does not cover the Ge'ez script (it maps it to [UNK]),
# which would make BERTScore uninformative.
BERTSCORE_MODEL = {"hf_id": "xlm-roberta-base", "num_layers": 9}

# --------------------------------------------------------------------------------------
# Hyper-parameters (CPU-feasible; see README "Deviations from the manuscript")
# --------------------------------------------------------------------------------------
SENTIMENT_MAX_LEN = 128
LORA = {"r": 8, "alpha": 16, "dropout": 0.1}

HPARAMS = {
    "mbert_sentiment": {"epochs": 3, "batch_size": 16, "lr": 3e-5, "weight_decay": 0.01, "warmup_ratio": 0.1},
    "bloomz_sentiment": {"epochs": 1, "batch_size": 8, "lr": 2e-4, "weight_decay": 0.0, "warmup_ratio": 0.06},
    "mt5_sentiment": {"epochs": 3, "batch_size": 16, "lr": 5e-4, "weight_decay": 0.0, "warmup_ratio": 0.0},
    "mt5_summarization": {"epochs": 5, "batch_size": 4, "lr": 5e-4, "max_source_len": 512, "max_target_len": 128},
    "bloomz_summarization": {"epochs": 1, "batch_size": 1, "grad_accum": 8, "lr": 2e-4,
                             "max_source_len": 512, "max_target_len": 128},
    "generation": {"max_new_tokens": 96, "num_beams": 1, "no_repeat_ngram_size": 3},
    "mitigation_lora": {"epochs": 3, "batch_size": 16, "lr": 5e-4, "cda_weight": 2.0},
}


def setup_env() -> None:
    """Keep every cache inside the repository's parent work directory (D:)."""
    work = REPO_ROOT.parent / ".work"
    os.environ.setdefault("HF_HOME", str(work / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for d in (DATA_RAW, DATA_PROCESSED, SPLITS_DIR, RESULTS_DIR, LOGS_DIR, CODECARBON_DIR,
              CHECKPOINT_DIR, LORA_DIR):
        d.mkdir(parents=True, exist_ok=True)

