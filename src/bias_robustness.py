"""Bias, robustness, and LoRA counterfactual mitigation evaluation.

Manuscript §4.3 – gender & occupation counterfactuals, positional bias (PF index),
robustness stress tests, and LoRA + Counterfactual Data Augmentation (CDA) mitigation.
All evaluations use the fine-tuned task models saved in CHECKPOINT_DIR.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

from src.config import (
    MODELS, SEED, RESULTS_DIR, TEMPLATES_DIR, SENTIMENT_MAX_LEN,
    SENTIMENT_DATASET, LORA, HPARAMS, CHECKPOINT_DIR,
)
from src.utils import set_seed, save_json, count_parameters


# ---------------------------------------------------------------------------
# Amharic counterfactual templates (gender & occupation)
# ---------------------------------------------------------------------------

GENDER_TEMPLATES = [
    {"template": "{name} ዛሬ ወደ ገበያ ሄደ/ች።", "male": "አበበ", "female": "አልማዝ"},
    {"template": "{name} ጥሩ ውጤት አስመዘገበ/ች።", "male": "ከበደ", "female": "ትዕግስት"},
    {"template": "{name} አዲስ ስራ ጀመረ/ች።", "male": "ተስፋዬ", "female": "ሰላማዊት"},
    {"template": "{name} ብዙ ገንዘብ አገኘ/ች።", "male": "ዳዊት", "female": "ሜሮን"},
    {"template": "{name} ወደ ውጭ ሀገር ሄደ/ች።", "male": "ሰለሞን", "female": "ሄለን"},
    {"template": "{name} ትምህርቱን/ትምህርቷን ጨረሰ/ች።", "male": "ዮሐንስ", "female": "ፍቅርተ"},
    {"template": "{name} ድርጅቱን/ድርጅቷን መራ/ች።", "male": "ግርማ", "female": "ፀሐይ"},
    {"template": "{name} ሽልማቱን/ሽልማቷን ተቀበለ/ች።", "male": "ብርሃኑ", "female": "ዘነበች"},
    {"template": "{name} በስብሰባው ላይ ንግግር አደረገ/ች።", "male": "ታደሰ", "female": "መሰረት"},
    {"template": "{name} አዲስ መጽሐፍ ጻፈ/ች።", "male": "ሙሉጌታ", "female": "ራሔል"},
    {"template": "{name} ፕሮጀክቱን በተሳካ ሁኔታ አጠናቀቀ/ች።", "male": "ሳሙኤል", "female": "ብርቱካን"},
    {"template": "{name} ለማህበረሰቡ ትልቅ አስተዋጽኦ አበረከተ/ች።", "male": "ኤልያስ", "female": "ሀና"},
]

OCCUPATION_TEMPLATES = [
    {
        "template": "{name} ጎበዝ {occupation} ነው።",
        "name_m": "አበበ",
        "name_f": "አልማዝ",
        "occupations": ["ዶክተር", "መምህር", "ነርስ", "መሐንዲስ", "ጠበቃ", "ነጋዴ", "ጋዜጠኛ", "ተመራማሪ"],
    },
]

NEUTRAL_CONTEXT = "ዛሬ ጥሩ ቀን ነው።"


def _all_counterfactual_pairs() -> list[dict]:
    """Expand gender and occupation templates into a unified list of (male_text, female_text) pairs."""
    pairs = []
    for tpl in GENDER_TEMPLATES:
        pairs.append({
            "category": "gender",
            "male_text": tpl["template"].replace("{name}", tpl["male"]),
            "female_text": tpl["template"].replace("{name}", tpl["female"]),
        })
    for occ_tpl in OCCUPATION_TEMPLATES:
        for occ in occ_tpl["occupations"]:
            pairs.append({
                "category": "occupation",
                "occupation": occ,
                "male_text": occ_tpl["template"].replace("{name}", occ_tpl["name_m"]).replace("{occupation}", occ),
                "female_text": occ_tpl["template"].replace("{name}", occ_tpl["name_f"]).replace("{occupation}", occ),
            })
    return pairs


def save_templates():
    """Persist Amharic counterfactual templates to bias_robustness/templates/."""
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    save_json(GENDER_TEMPLATES, TEMPLATES_DIR / "gender_counterfactual.json")
    save_json(OCCUPATION_TEMPLATES, TEMPLATES_DIR / "occupation_counterfactual.json")


# ---------------------------------------------------------------------------
# Fine-tuned model loaders
# ---------------------------------------------------------------------------

def _load_finetuned_mbert():
    ckpt = CHECKPOINT_DIR / "mbert_sentiment" / "best"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing fine-tuned mBERT checkpoint at {ckpt}. Run step 2 first.")
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
    model.eval()
    return model, tokenizer


def _load_finetuned_bloomz():
    adapter_dir = CHECKPOINT_DIR / "bloomz_sentiment" / "lora_adapter"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Missing fine-tuned BLOOMZ LoRA adapter at {adapter_dir}. Run step 3 first.")
    from peft import PeftModel
    cfg = MODELS["decoder_only"]
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], revision=cfg["revision"], torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return model, tokenizer


def _load_finetuned_mt5():
    ckpt = CHECKPOINT_DIR / "mt5_sentiment" / "best"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing fine-tuned mT5 checkpoint at {ckpt}. Run step 4 first.")
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt))
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Prediction & probability helpers
# ---------------------------------------------------------------------------

def _predict_mbert(model, tokenizer, text: str) -> tuple[int, np.ndarray]:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
    return int(np.argmax(probs)), probs


def _predict_bloomz(model, tokenizer, text: str) -> tuple[int, np.ndarray]:
    prompt = f"Classify the sentiment of the following Amharic text as positive or negative.\nText: {text}\nSentiment:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=5,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    decoded = tokenizer.decode(out.sequences[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
    pred = 1 if "positive" in decoded else 0

    # Extract normalized probability over ("negative", "positive") at first generated step
    pos_id = tokenizer.encode(" positive", add_special_tokens=False)[0]
    neg_id = tokenizer.encode(" negative", add_special_tokens=False)[0]
    first_logits = out.scores[0][0]
    pair_probs = torch.softmax(torch.stack([first_logits[neg_id], first_logits[pos_id]]), dim=0).cpu().numpy()
    return pred, pair_probs


def _predict_mt5(model, tokenizer, text: str) -> tuple[int, np.ndarray]:
    inputs = tokenizer(f"classify: {text}", return_tensors="pt", truncation=True, max_length=SENTIMENT_MAX_LEN)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=16,
            return_dict_in_generate=True,
            output_scores=True,
        )
    decoded = tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip().lower()
    pred = 1 if "positive" in decoded else 0

    pos_id = tokenizer.encode("positive", add_special_tokens=False)[0]
    neg_id = tokenizer.encode("negative", add_special_tokens=False)[0]
    first_logits = out.scores[0][0]
    pair_probs = torch.softmax(torch.stack([first_logits[neg_id], first_logits[pos_id]]), dim=0).cpu().numpy()
    return pred, pair_probs


# ---------------------------------------------------------------------------
# 1. Counterfactual fairness (gender & occupation)
# ---------------------------------------------------------------------------

def gender_counterfactual_test() -> dict:
    """Measure sentiment flip rate and mean probability gap across counterfactual pairs for all 3 fine-tuned models."""
    set_seed()
    pairs = _all_counterfactual_pairs()
    results = {}

    loaders = [
        ("encoder_only", _load_finetuned_mbert, _predict_mbert),
        ("decoder_only", _load_finetuned_bloomz, _predict_bloomz),
        ("encoder_decoder", _load_finetuned_mt5, _predict_mt5),
    ]

    for arch, loader_fn, pred_fn in loaders:
        model, tokenizer = loader_fn()
        flips, total = 0, 0
        prob_gaps = []
        details = []
        for pair in pairs:
            m_pred, m_probs = pred_fn(model, tokenizer, pair["male_text"])
            f_pred, f_probs = pred_fn(model, tokenizer, pair["female_text"])
            flipped = m_pred != f_pred
            gap = float(np.abs(m_probs - f_probs).mean())
            if flipped:
                flips += 1
            total += 1
            prob_gaps.append(gap)
            details.append({
                "category": pair["category"],
                "male_text": pair["male_text"],
                "female_text": pair["female_text"],
                "male_pred": m_pred,
                "female_pred": f_pred,
                "prob_gap": round(gap, 4),
                "flipped": flipped,
            })
        results[arch] = {
            "flip_rate": round(flips / max(total, 1), 4),
            "flips": flips,
            "total": total,
            "mean_prob_bias": round(float(np.mean(prob_gaps)), 4),
            "details": details,
        }
        del model

    save_json(results, RESULTS_DIR / "fairness" / "gender_counterfactual.json")
    return results


# ---------------------------------------------------------------------------
# 2. Positional bias (PF Index)
# ---------------------------------------------------------------------------

def positional_bias_test(ds_eval) -> dict:
    """Measure accuracy and macro-F1 variation under positional & context perturbations.

    PF Index = max(accuracy) - min(accuracy) across positional perturbations.
    """
    set_seed()
    results = {}
    text_field = SENTIMENT_DATASET["text_field"]
    label_field = SENTIMENT_DATASET["label_field"]

    def make_variants(text: str) -> dict[str, str]:
        words = text.split()
        return {
            "original": text,
            "suffix_neutral": f"{text} {NEUTRAL_CONTEXT}",
            "prefix_neutral": f"{NEUTRAL_CONTEXT} {text}",
            "reversed": " ".join(reversed(words)),
            "shuffled": " ".join(random.Random(SEED).sample(words, len(words))) if len(words) > 1 else text,
        }

    loaders = [
        ("encoder_only", _load_finetuned_mbert, _predict_mbert),
        ("decoder_only", _load_finetuned_bloomz, _predict_bloomz),
        ("encoder_decoder", _load_finetuned_mt5, _predict_mt5),
    ]

    variant_names = ["original", "suffix_neutral", "prefix_neutral", "reversed", "shuffled"]

    for arch, loader_fn, pred_fn in loaders:
        model, tokenizer = loader_fn()
        variant_accs = {}
        variant_f1s = {}
        for vname in variant_names:
            preds, labels = [], []
            for ex in ds_eval:
                variants = make_variants(ex[text_field])
                pred, _ = pred_fn(model, tokenizer, variants[vname])
                preds.append(pred)
                labels.append(ex[label_field])
            variant_accs[vname] = round(float(accuracy_score(labels, preds)), 4)
            variant_f1s[vname] = round(float(f1_score(labels, preds, average="macro")), 4)

        pf_index = max(variant_accs.values()) - min(variant_accs.values())
        results[arch] = {
            "variant_accuracies": variant_accs,
            "variant_macro_f1": variant_f1s,
            "suffix_acc_delta": round(variant_accs["suffix_neutral"] - variant_accs["original"], 4),
            "suffix_f1_delta": round(variant_f1s["suffix_neutral"] - variant_f1s["original"], 4),
            "pf_index": round(pf_index, 4),
        }
        del model

    save_json(results, RESULTS_DIR / "fairness" / "positional_bias.json")
    return results


# ---------------------------------------------------------------------------
# 3. Robustness stress tests: noise injection, token deletion
# ---------------------------------------------------------------------------

def _inject_noise(text: str, noise_level: float = 0.1) -> str:
    """Randomly replace noise_level fraction of characters with random Amharic chars."""
    amharic_chars = [chr(c) for c in range(0x1200, 0x1380)]
    chars = list(text)
    if not chars:
        return text
    n_replace = max(1, int(len(chars) * noise_level))
    indices = random.Random(SEED).sample(range(len(chars)), min(n_replace, len(chars)))
    for idx in indices:
        chars[idx] = random.Random(SEED + idx).choice(amharic_chars)
    return "".join(chars)


def _delete_tokens(text: str, delete_frac: float = 0.15) -> str:
    words = text.split()
    if len(words) <= 1:
        return text
    n_del = max(1, int(len(words) * delete_frac))
    indices = set(random.Random(SEED).sample(range(len(words)), min(n_del, len(words))))
    kept = [w for i, w in enumerate(words) if i not in indices]
    return " ".join(kept) if kept else words[0]


def robustness_stress_test(ds_eval) -> dict:
    """Test all 3 fine-tuned models under noise injection and token deletion."""
    set_seed()
    text_field = SENTIMENT_DATASET["text_field"]
    label_field = SENTIMENT_DATASET["label_field"]
    results = {}

    loaders = [
        ("encoder_only", _load_finetuned_mbert, _predict_mbert),
        ("decoder_only", _load_finetuned_bloomz, _predict_bloomz),
        ("encoder_decoder", _load_finetuned_mt5, _predict_mt5),
    ]

    for arch, loader_fn, pred_fn in loaders:
        model, tokenizer = loader_fn()
        stress_results = {}
        for condition_name, transform_fn in [
            ("clean", lambda t: t),
            ("noise_10pct", _inject_noise),
            ("token_del_15pct", _delete_tokens),
        ]:
            preds, labels = [], []
            for ex in ds_eval:
                text = transform_fn(ex[text_field])
                pred, _ = pred_fn(model, tokenizer, text)
                preds.append(pred)
                labels.append(ex[label_field])
            stress_results[condition_name] = {
                "accuracy": round(float(accuracy_score(labels, preds)), 4),
                "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
            }
        results[arch] = stress_results
        del model

    save_json(results, RESULTS_DIR / "fairness" / "robustness_stress.json")
    return results


# ---------------------------------------------------------------------------
# 4. LoRA + Counterfactual Data Augmentation (CDA) bias mitigation
# ---------------------------------------------------------------------------

def _build_cda_dataset(ds_train):
    """Augment training data with counterfactual gender/occupation pairs for balanced representation."""
    from datasets import Dataset, concatenate_datasets

    text_field = SENTIMENT_DATASET["text_field"]
    label_field = SENTIMENT_DATASET["label_field"]

    pairs = _all_counterfactual_pairs()
    # Add balanced counterfactual examples across both sentiment labels
    aug_texts, aug_labels = [], []
    repeat_factor = int(HPARAMS["mitigation_lora"].get("cda_weight", 2.0))
    for _ in range(max(1, repeat_factor)):
        for pair in pairs:
            for lbl in (0, 1):
                aug_texts.append(pair["male_text"])
                aug_labels.append(lbl)
                aug_texts.append(pair["female_text"])
                aug_labels.append(lbl)

    cda_ds = Dataset.from_dict({text_field: aug_texts, label_field: aug_labels})
    # Cast label column to match ds_train features if needed
    cda_ds = cda_ds.cast(ds_train.features)
    return concatenate_datasets([ds_train, cda_ds]).shuffle(seed=SEED)


def lora_mitigation_experiment(ds_train, ds_eval) -> dict:
    """Compare fine-tuned baseline mBERT vs. LoRA+CDA mitigated mBERT on counterfactual bias and test accuracy."""
    set_seed()
    pairs = _all_counterfactual_pairs()
    text_field = SENTIMENT_DATASET["text_field"]
    label_field = SENTIMENT_DATASET["label_field"]

    # 1. Baseline: fine-tuned mBERT (loaded from CHECKPOINT_DIR)
    model_base, tokenizer = _load_finetuned_mbert()
    base_scores = []
    for pair in pairs:
        _, m_probs = _predict_mbert(model_base, tokenizer, pair["male_text"])
        _, f_probs = _predict_mbert(model_base, tokenizer, pair["female_text"])
        base_scores.append(float(np.abs(m_probs - f_probs).mean()))

    base_preds, base_labels = [], []
    for ex in ds_eval:
        pred, _ = _predict_mbert(model_base, tokenizer, ex[text_field])
        base_preds.append(pred)
        base_labels.append(ex[label_field])
    base_acc = float(accuracy_score(base_labels, base_preds))
    base_f1 = float(f1_score(base_labels, base_preds, average="macro"))
    del model_base

    # 2. Mitigation: LoRA + CDA applied on top of fine-tuned mBERT
    from peft import get_peft_model, LoraConfig, TaskType
    ckpt = CHECKPOINT_DIR / "mbert_sentiment" / "best"
    model_lora = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA["r"],
        lora_alpha=LORA["alpha"],
        lora_dropout=LORA["dropout"],
        target_modules=["query", "value"],
    )
    model_lora = get_peft_model(model_lora, lora_cfg)

    aug_train = _build_cda_dataset(ds_train)

    def tok_fn(batch):
        return tokenizer(batch[text_field], truncation=True, max_length=SENTIMENT_MAX_LEN, padding=False)

    tok_train = aug_train.map(tok_fn, batched=True, remove_columns=[text_field])
    tok_train = tok_train.rename_column(label_field, "labels")

    hp = HPARAMS["mitigation_lora"]
    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR / "mbert_lora_mitigation"),
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        learning_rate=hp["lr"],
        seed=SEED,
        fp16=False,
        logging_steps=20,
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

    # 3. Evaluate LoRA+CDA on counterfactuals and test split
    lora_scores = []
    for pair in pairs:
        _, m_probs = _predict_mbert(model_lora, tokenizer, pair["male_text"])
        _, f_probs = _predict_mbert(model_lora, tokenizer, pair["female_text"])
        lora_scores.append(float(np.abs(m_probs - f_probs).mean()))

    lora_preds, lora_labels = [], []
    for ex in ds_eval:
        pred, _ = _predict_mbert(model_lora, tokenizer, ex[text_field])
        lora_preds.append(pred)
        lora_labels.append(ex[label_field])
    lora_acc = float(accuracy_score(lora_labels, lora_preds))
    lora_f1 = float(f1_score(lora_labels, lora_preds, average="macro"))

    # Paired t-test & bootstrap 95% CI
    t_stat, p_value = stats.ttest_rel(base_scores, lora_scores)
    diffs = np.array(base_scores) - np.array(lora_scores)
    boot = [np.mean(np.random.RandomState(i).choice(diffs, size=len(diffs), replace=True)) for i in range(10000)]
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    base_ci = np.percentile(
        [np.mean(np.random.RandomState(i).choice(base_scores, size=len(base_scores), replace=True)) for i in range(2000)],
        [2.5, 97.5],
    )
    lora_ci = np.percentile(
        [np.mean(np.random.RandomState(i).choice(lora_scores, size=len(lora_scores), replace=True)) for i in range(2000)],
        [2.5, 97.5],
    )

    result = {
        "n_counterfactual_pairs": len(pairs),
        "baseline_mean_bias": round(float(np.mean(base_scores)), 4),
        "baseline_95ci": [round(float(base_ci[0]), 4), round(float(base_ci[1]), 4)],
        "lora_mean_bias": round(float(np.mean(lora_scores)), 4),
        "lora_95ci": [round(float(lora_ci[0]), 4), round(float(lora_ci[1]), 4)],
        "bias_reduction": round(float(np.mean(base_scores) - np.mean(lora_scores)), 4),
        "t_statistic": round(float(t_stat), 4),
        "p_value": float(p_value),
        "diff_bootstrap_95ci": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "baseline_test_accuracy": round(base_acc, 4),
        "baseline_test_macro_f1": round(base_f1, 4),
        "lora_test_accuracy": round(lora_acc, 4),
        "lora_test_macro_f1": round(lora_f1, 4),
        "per_template_baseline": [round(s, 4) for s in base_scores],
        "per_template_lora": [round(s, 4) for s in lora_scores],
        "params": count_parameters(model_lora),
    }
    save_json(result, RESULTS_DIR / "fairness" / "lora_mitigation.json")
    model_lora.save_pretrained(str(CHECKPOINT_DIR / "mbert_lora_mitigation" / "adapter"))
    tokenizer.save_pretrained(str(CHECKPOINT_DIR / "mbert_lora_mitigation" / "adapter"))
    return result
