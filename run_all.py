"""Run all experiments sequentially.

Usage:
    python run_all.py           # run everything
    python run_all.py --step 1  # run only step 1 (data loading)
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import setup_env, RESULTS_DIR, LOGS_DIR
from src.utils import set_seed, save_json, environment_info


def step1_data():
    """Step 1: Load and preprocess datasets."""
    print("=" * 60)
    print("STEP 1: Data loading and preprocessing")
    print("=" * 60)
    from src.preprocessing import load_sentiment, load_summarization, save_split_manifest, dataset_summary

    sentiment_ds = load_sentiment()
    summ_ds = load_summarization()

    save_split_manifest(sentiment_ds, "sentiment")
    save_split_manifest(summ_ds, "summarization")

    info = {
        "sentiment": dataset_summary(sentiment_ds, "amharic-sentiment"),
        "summarization": dataset_summary(summ_ds, "amharic-summarization-eval-500"),
    }
    save_json(info, RESULTS_DIR / "dataset_info.json")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return sentiment_ds, summ_ds


def step2_mbert(sentiment_ds):
    """Step 2: mBERT sentiment."""
    print("=" * 60)
    print("STEP 2: mBERT sentiment fine-tuning and evaluation")
    print("=" * 60)
    from src.sentiment import train_mbert_sentiment
    result = train_mbert_sentiment(sentiment_ds)
    print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2, default=str))
    return result


def step3_bloomz(sentiment_ds, summ_ds):
    """Step 3: BLOOMZ sentiment + summarization."""
    print("=" * 60)
    print("STEP 3: BLOOMZ-560M sentiment and summarization")
    print("=" * 60)
    from src.sentiment import train_bloomz_sentiment
    from src.summarization import train_bloomz_summarization

    sent_result = train_bloomz_sentiment(sentiment_ds)
    print("Sentiment:", json.dumps({k: v for k, v in sent_result.items() if k != "classification_report"}, indent=2, default=str))

    summ_result = train_bloomz_summarization(summ_ds)
    print("Summarization:", json.dumps({k: v for k, v in summ_result.items() if k != "sample_predictions"}, indent=2, default=str))
    return sent_result, summ_result


def step4_mt5(sentiment_ds, summ_ds):
    """Step 4: mT5 sentiment + summarization."""
    print("=" * 60)
    print("STEP 4: mT5-small sentiment and summarization")
    print("=" * 60)
    from src.sentiment import train_mt5_sentiment
    from src.summarization import train_mt5_summarization

    sent_result = train_mt5_sentiment(sentiment_ds)
    print("Sentiment:", json.dumps({k: v for k, v in sent_result.items() if k != "classification_report"}, indent=2, default=str))

    summ_result = train_mt5_summarization(summ_ds)
    print("Summarization:", json.dumps({k: v for k, v in summ_result.items() if k != "sample_predictions"}, indent=2, default=str))
    return sent_result, summ_result


def step5_efficiency():
    """Step 5: Efficiency and CodeCarbon."""
    print("=" * 60)
    print("STEP 5: Efficiency measurement and CodeCarbon")
    print("=" * 60)
    from src.efficiency import measure_efficiency, run_codecarbon_benchmark

    eff = measure_efficiency()
    print(json.dumps(eff, indent=2, default=str))

    cc = run_codecarbon_benchmark()
    print("CodeCarbon:", json.dumps(cc, indent=2, default=str))
    return eff, cc


def step6_bias(sentiment_ds):
    """Step 6: Bias, robustness, and LoRA mitigation."""
    print("=" * 60)
    print("STEP 6: Bias and robustness evaluation")
    print("=" * 60)
    from src.bias_robustness import (
        save_templates, gender_counterfactual_test,
        positional_bias_test, robustness_stress_test,
        lora_mitigation_experiment,
    )

    save_templates()

    eval_split = sentiment_ds.get("test") or sentiment_ds.get("dev")

    gc = gender_counterfactual_test()
    print("Gender counterfactual:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in gc.items()}, indent=2))

    pb = positional_bias_test(eval_split)
    print("Positional bias:", json.dumps(pb, indent=2))

    rob = robustness_stress_test(eval_split)
    print("Robustness:", json.dumps(rob, indent=2))

    lora = lora_mitigation_experiment(sentiment_ds["train"], eval_split)
    print("LoRA mitigation:", json.dumps({k: v for k, v in lora.items() if k not in ("per_template_baseline", "per_template_lora")}, indent=2))

    return gc, pb, rob, lora


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=0, help="Run only this step (1-6). 0 = all.")
    args = parser.parse_args()

    setup_env()
    set_seed()
    save_json(environment_info(), LOGS_DIR / "environment.json")

    sentiment_ds, summ_ds = None, None

    steps = range(1, 7) if args.step == 0 else [args.step]

    for s in steps:
        try:
            if s == 1:
                sentiment_ds, summ_ds = step1_data()
            elif s == 2:
                if sentiment_ds is None:
                    sentiment_ds, summ_ds = step1_data()
                step2_mbert(sentiment_ds)
            elif s == 3:
                if sentiment_ds is None:
                    sentiment_ds, summ_ds = step1_data()
                step3_bloomz(sentiment_ds, summ_ds)
            elif s == 4:
                if sentiment_ds is None:
                    sentiment_ds, summ_ds = step1_data()
                step4_mt5(sentiment_ds, summ_ds)
            elif s == 5:
                step5_efficiency()
            elif s == 6:
                if sentiment_ds is None:
                    sentiment_ds, summ_ds = step1_data()
                step6_bias(sentiment_ds)
        except Exception:
            print(f"\n{'!' * 60}")
            print(f"STEP {s} FAILED:")
            traceback.print_exc()
            print(f"{'!' * 60}\n")

    print("\n" + "=" * 60)
    print("ALL STEPS COMPLETE. Results in:", RESULTS_DIR)
    print("=" * 60)
    if args.step == 0:
        from src.plotting import generate_all_figures
        figs = generate_all_figures()
        print("Generated figures:", [str(p) for p in figs])


if __name__ == "__main__":
    main()

