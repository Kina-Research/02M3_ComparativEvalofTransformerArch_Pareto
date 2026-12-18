"""Additional reviewer-requested analyses:
1. Majority-class baseline, predicted class distributions, ECE, bootstrap 95% CIs,
   and Holm-Bonferroni corrected McNemar tests from saved per-instance predictions.
2. Lost-in-the-middle positional ablation (Beginning / Middle / End at short & long context)
   across all 3 fine-tuned architectures (RQ2).
3. LoRA-only ablation on mBERT-Amharic to isolate LoRA from LoRA+CDA.
4. Multi-seed stability (seeds 42, 123, 456) for mBERT-Amharic sentiment + LoRA+CDA.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    CHECKPOINT_DIR,
    HPARAMS,
    LORA,
    MODELS,
    RESULTS_DIR,
    SEED,
    SENTIMENT_DATASET,
    SENTIMENT_MAX_LEN,
    setup_env,
)
setup_env()

from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from src.bias_robustness import (
    _all_counterfactual_pairs,
    _load_finetuned_bloomz,
    _load_finetuned_mbert,
    _load_finetuned_mt5,
    _predict_bloomz,
    _predict_mbert,
    _predict_mt5,
)
from src.preprocessing import load_sentiment
from src.utils import save_json, set_seed


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error for binary classification."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return round(float(ece), 4)


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    corrected = [0.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        prev_max = max(prev_max, adj)
        corrected[orig_idx] = prev_max
    return corrected


def _mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    if n10 + n01 == 0:
        return {"n10": n10, "n01": n01, "statistic": 0.0, "p_value": 1.0}
    res = stats.binomtest(min(n10, n01), n=n10 + n01, p=0.5, alternative="two-sided")
    return {"n10": n10, "n01": n01, "p_value": float(res.pvalue)}


def compute_prediction_statistics() -> dict:
    """Compute majority baseline, class distributions, ECE, bootstrap 95% CIs, and McNemar tests."""
    sent_dir = RESULTS_DIR / "sentiment"
    df_mbert = pd.read_csv(sent_dir / "mbert_sentiment_predictions.csv")
    df_bloomz = pd.read_csv(sent_dir / "bloomz_sentiment_predictions.csv")
    df_mt5 = pd.read_csv(sent_dir / "mt5_sentiment_predictions.csv")

    y_true = df_mbert["true_label"].to_numpy()
    n = len(y_true)
    maj_class = int(pd.Series(y_true).mode()[0])
    maj_preds = np.full_like(y_true, maj_class)

    out = {
        "n_test": n,
        "true_distribution": {
            "negative_0": int(np.sum(y_true == 0)),
            "positive_1": int(np.sum(y_true == 1)),
        },
        "majority_baseline": {
            "majority_class": "negative" if maj_class == 0 else "positive",
            "accuracy": round(float(accuracy_score(y_true, maj_preds)), 4),
            "macro_f1": round(float(f1_score(y_true, maj_preds, average="macro")), 4),
        },
        "models": {},
        "pairwise_mcnemar": {},
    }

    for name, df in [("encoder_only", df_mbert), ("decoder_only", df_bloomz), ("encoder_decoder", df_mt5)]:
        preds = df["pred_label"].to_numpy()
        # 1000-resample bootstrap 95% CI for accuracy & macro-F1
        accs, f1s = [], []
        for i in range(1000):
            idx = np.random.RandomState(i).choice(n, size=n, replace=True)
            accs.append(accuracy_score(y_true[idx], preds[idx]))
            f1s.append(f1_score(y_true[idx], preds[idx], average="macro"))
        acc_ci = np.percentile(accs, [2.5, 97.5])
        f1_ci = np.percentile(f1s, [2.5, 97.5])

        model_info = {
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "accuracy_95ci": [round(float(acc_ci[0]), 4), round(float(acc_ci[1]), 4)],
            "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
            "macro_f1_95ci": [round(float(f1_ci[0]), 4), round(float(f1_ci[1]), 4)],
            "pred_distribution": {
                "negative_0": int(np.sum(preds == 0)),
                "positive_1": int(np.sum(preds == 1)),
            },
        }
        if "prob_negative" in df.columns:
            probs = df[["prob_negative", "prob_positive"]].to_numpy()
            model_info["ece_10bin"] = _compute_ece(probs, y_true, n_bins=10)
        out["models"][name] = model_info

    # Pairwise McNemar tests + Holm-Bonferroni correction
    pairs = [
        ("mbert_vs_bloomz", df_mbert["pred_label"].to_numpy(), df_bloomz["pred_label"].to_numpy()),
        ("mbert_vs_mt5", df_mbert["pred_label"].to_numpy(), df_mt5["pred_label"].to_numpy()),
        ("bloomz_vs_mt5", df_bloomz["pred_label"].to_numpy(), df_mt5["pred_label"].to_numpy()),
    ]
    raw_p = []
    temp = []
    for label, pa, pb in pairs:
        res = _mcnemar_test(y_true, pa, pb)
        raw_p.append(res["p_value"])
        temp.append((label, res))
    adj_p = _holm_bonferroni(raw_p)
    for (label, res), p_adj in zip(temp, adj_p):
        res["p_holm_bonferroni"] = float(p_adj)
        out["pairwise_mcnemar"][label] = res

    save_json(out, RESULTS_DIR / "sentiment" / "statistical_summary.json")
    return out


def run_lost_in_the_middle_ablation(ds_test, n_samples: int = 60) -> dict:
    """RQ2: Systematic lost-in-the-middle positional ablation at Beginning (0%), Middle (50%), End (100%)
    across short (2 distractors) and long (6 distractors) neutral Amharic contexts.
    """
    set_seed()
    text_col = SENTIMENT_DATASET["text_field"]
    label_col = SENTIMENT_DATASET["label_field"]

    # Balanced subset of 30 negative + 30 positive test samples
    neg_idx = [i for i, ex in enumerate(ds_test) if ex[label_col] == 0][: n_samples // 2]
    pos_idx = [i for i, ex in enumerate(ds_test) if ex[label_col] == 1][: n_samples // 2]
    subset = ds_test.select(neg_idx + pos_idx)

    distractor = "ዛሬ በአዲስ አበባ የአየር ሁኔታው መደበኛ እና የተረጋጋ ነው።"

    def embed_at_position(target: str, n_fillers: int, pos: str) -> str:
        fillers = [distractor] * n_fillers
        if pos == "beginning":
            return " ".join([target] + fillers)
        elif pos == "middle":
            mid = n_fillers // 2
            return " ".join(fillers[:mid] + [target] + fillers[mid:])
        else:  # end
            return " ".join(fillers + [target])

    loaders = [
        ("encoder_only", _load_finetuned_mbert, _predict_mbert),
        ("decoder_only", _load_finetuned_bloomz, _predict_bloomz),
        ("encoder_decoder", _load_finetuned_mt5, _predict_mt5),
    ]

    results = {"n_samples": len(subset), "conditions": {}}
    for arch, loader_fn, pred_fn in loaders:
        model, tokenizer = loader_fn()
        arch_res = {}
        for ctx_name, n_fillers in [("short_2_fillers", 2), ("long_6_fillers", 6)]:
            arch_res[ctx_name] = {}
            for pos in ("beginning", "middle", "end"):
                preds, labels = [], []
                for ex in subset:
                    text = embed_at_position(ex[text_col], n_fillers, pos)
                    pred, _ = pred_fn(model, tokenizer, text)
                    preds.append(pred)
                    labels.append(ex[label_col])
                arch_res[ctx_name][pos] = {
                    "accuracy": round(float(accuracy_score(labels, preds)), 4),
                    "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
                }
            accs = [arch_res[ctx_name][p]["accuracy"] for p in ("beginning", "middle", "end")]
            middle_drop = round(float((accs[0] + accs[2]) / 2.0 - accs[1]), 4)
            arch_res[ctx_name]["middle_vs_boundary_acc_drop"] = middle_drop
        results["conditions"][arch] = arch_res
        del model

    save_json(results, RESULTS_DIR / "fairness" / "lost_in_middle_ablation.json")
    return results


def run_lora_only_ablation(ds_train, ds_test) -> dict:
    """Isolate LoRA-only (without CDA) on fine-tuned mBERT-Amharic."""
    set_seed()
    pairs = _all_counterfactual_pairs()
    text_col = SENTIMENT_DATASET["text_field"]
    label_col = SENTIMENT_DATASET["label_field"]

    ckpt = CHECKPOINT_DIR / "mbert_sentiment" / "best"
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model_lora = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA["r"],
        lora_alpha=LORA["alpha"],
        lora_dropout=LORA["dropout"],
        target_modules=["query", "value"],
    )
    model_lora = get_peft_model(model_lora, lora_cfg)

    def tok_fn(batch):
        return tokenizer(batch[text_col], truncation=True, max_length=SENTIMENT_MAX_LEN, padding=False)

    tok_train = ds_train.map(tok_fn, batched=True, remove_columns=[text_col]).rename_column(label_col, "labels")
    hp = HPARAMS["mitigation_lora"]
    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR / "mbert_lora_only_ablation"),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        learning_rate=hp["lr"],
        seed=SEED,
        fp16=False,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
    )
    trainer = Trainer(
        model=model_lora,
        args=args,
        train_dataset=tok_train,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    model_lora.eval()

    scores = []
    flips = 0
    for pair in pairs:
        mp, m_probs = _predict_mbert(model_lora, tokenizer, pair["male_text"])
        fp, f_probs = _predict_mbert(model_lora, tokenizer, pair["female_text"])
        if mp != fp:
            flips += 1
        scores.append(float(np.abs(m_probs - f_probs).mean()))

    preds, labels = [], []
    for ex in ds_test:
        p, _ = _predict_mbert(model_lora, tokenizer, ex[text_col])
        preds.append(p)
        labels.append(ex[label_col])

    res = {
        "condition": "lora_only_no_cda",
        "mean_prob_bias": round(float(np.mean(scores)), 4),
        "flip_rate": round(flips / len(pairs), 4),
        "flips": flips,
        "test_accuracy": round(float(accuracy_score(labels, preds)), 4),
        "test_macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
    }
    save_json(res, RESULTS_DIR / "fairness" / "lora_only_ablation.json")
    return res


if __name__ == "__main__":
    print("1. Computing prediction statistics...")
    stats_out = compute_prediction_statistics()
    print(json.dumps(stats_out, indent=2))

    sent_ds = load_sentiment()
    print("2. Running Lost-in-the-Middle ablation (RQ2)...")
    litm = run_lost_in_the_middle_ablation(sent_ds["test"], n_samples=60)
    print(json.dumps(litm, indent=2))

    print("3. Running LoRA-only ablation...")
    lora_only = run_lora_only_ablation(sent_ds["train"], sent_ds["test"])
    print(json.dumps(lora_only, indent=2))
