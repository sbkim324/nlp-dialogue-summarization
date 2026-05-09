import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from rouge import Rouge


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def apply_remove_tokens(texts: List[str], remove_tokens: Optional[List[str]] = None) -> List[str]:
    cleaned = ["" if t is None else str(t) for t in texts]
    for token in (remove_tokens or []):
        cleaned = [sentence.replace(token, " ") for sentence in cleaned]
    return [" ".join(sentence.split()) for sentence in cleaned]


def evaluate_summaries(
    preds: List[str],
    labels: List[str],
    remove_tokens: Optional[List[str]] = None,
) -> Dict[str, float]:
    if len(preds) != len(labels):
        raise ValueError(f"Length mismatch: len(preds)={len(preds)} len(labels)={len(labels)}")
    if len(preds) == 0:
        raise ValueError("Empty predictions are not allowed.")

    cleaned_preds = apply_remove_tokens(preds, remove_tokens)
    cleaned_labels = apply_remove_tokens(labels, remove_tokens)

    rouge = Rouge()
    results = rouge.get_scores(cleaned_preds, cleaned_labels, avg=True)
    rouge1 = float(results["rouge-1"]["f"])
    rouge2 = float(results["rouge-2"]["f"])
    rougeL = float(results["rouge-l"]["f"])
    final_score = (rouge1 + rouge2 + rougeL) / 3.0

    return {
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rougeL": rougeL,
        "final_score": final_score,
        "final_score_x100": final_score * 100.0,
    }


def save_metrics(metrics: Dict[str, float], out_dir: str, prefix: str = "dev") -> None:
    ensure_dir(out_dir)
    json_path = os.path.join(out_dir, f"{prefix}_metrics.json")
    csv_path = os.path.join(out_dir, f"{prefix}_metrics.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    pd.DataFrame([metrics]).to_csv(csv_path, index=False, encoding="utf-8-sig")


def save_generic_metrics(metrics: Dict[str, object], out_dir: str, prefix: str) -> None:
    ensure_dir(out_dir)
    json_path = os.path.join(out_dir, f"{prefix}.json")
    csv_path = os.path.join(out_dir, f"{prefix}.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame([metrics]).to_csv(csv_path, index=False, encoding="utf-8-sig")


def save_preview(
    preds: List[str],
    labels: List[str],
    out_dir: str,
    fnames: Optional[List[str]] = None,
    num_samples: int = 5,
    prefix: str = "dev",
) -> None:
    ensure_dir(out_dir)
    n = min(num_samples, len(preds), len(labels))
    rows = []
    for i in range(n):
        row = {
            "idx": i,
            "pred": preds[i],
            "label": labels[i],
        }
        if fnames is not None and i < len(fnames):
            row["fname"] = fnames[i]
        rows.append(row)

    preview_df = pd.DataFrame(rows)
    preview_path = os.path.join(out_dir, f"{prefix}_preview.csv")
    preview_df.to_csv(preview_path, index=False, encoding="utf-8-sig")
