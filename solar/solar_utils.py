import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import yaml
from tqdm import tqdm


BR_RE = re.compile(r"<\s*br\s*/?\s*>", flags=re.IGNORECASE)
SPEAKER_TURN_RE = re.compile(r"\s*#\s*Person\s*([0-9]+)\s*#\s*:", flags=re.IGNORECASE)
PERSON_TOKEN_RE = re.compile(r"#\s*Person\s*([0-9]+)\s*#", flags=re.IGNORECASE)
SUMMARY_PREFIX_RE = re.compile(r"^\s*(summary|요약|요약문)\s*[:：]\s*", flags=re.IGNORECASE)
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(config_dir: Path, raw_path: Optional[str]) -> Optional[str]:
    if not raw_path:
        return raw_path
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    return str((config_dir / path).resolve())


def load_config(config_path: str = "solar_config.yaml") -> Dict:
    candidate = Path(config_path)
    if not candidate.is_absolute() and not candidate.exists():
        script_relative = Path(__file__).resolve().parent / config_path
        if script_relative.exists():
            candidate = script_relative

    candidate = candidate.resolve()
    with candidate.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config_dir = candidate.parent
    config["general"]["data_path"] = resolve_path(config_dir, config["general"]["data_path"])
    config["solar"]["env_path"] = resolve_path(config_dir, config["solar"].get("env_path", "../.env"))
    config["solar"]["result_path"] = resolve_path(config_dir, config["solar"].get("result_path", "./prediction_solar/"))
    config["_config_path"] = str(candidate)
    return config


def load_env_file(env_path: Optional[str]) -> Optional[Path]:
    if not env_path:
        return None
    path = Path(env_path)
    if not path.exists():
        return None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]
        os.environ.setdefault(key, value)
    return path


def normalize_dialogue(text: object) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\\n", "\n")
    text = BR_RE.sub("\n", text)
    text = SPEAKER_TURN_RE.sub(r"\n#Person\1#: ", text)
    text = PERSON_TOKEN_RE.sub(r"#Person\1#", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return MULTI_NEWLINE_RE.sub("\n", "\n".join(lines)).strip()


def clean_summary(text: object, remove_tokens: Optional[Sequence[str]] = None) -> str:
    summary = "" if text is None else str(text).strip()
    if summary.startswith("```"):
        summary = summary[3:]
    if summary.endswith("```"):
        summary = summary[:-3]
    summary = SUMMARY_PREFIX_RE.sub("", summary.strip())
    for token in remove_tokens or []:
        summary = summary.replace(token, " ")
    summary = PERSON_TOKEN_RE.sub(r"#Person\1#", summary)
    summary = summary.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return " ".join(summary.split())


def get_remove_tokens(config: Dict) -> List[str]:
    return list(config.get("postprocess", {}).get("remove_tokens") or [])


def build_system_prompt(config: Dict) -> str:
    prompt_cfg = config.get("prompt", {})
    content = str(
        prompt_cfg.get("system_prompt")
        or (
            "너는 대회용 한국어 대화 요약기다. 입력 대화의 핵심 사건, 의도, 결정, "
            "후속 행동만 관찰자 시점의 공식 문체로 간결하게 요약한다. 대화에 명시된 "
            "사실만 사용하고, 실제 이름과 #Person# 및 개인정보 마스킹 토큰은 원문 "
            "기준으로 보존한다. 출력은 요약문만 작성한다."
        )
    ).strip()
    if bool(prompt_cfg.get("use_system_competition_context", False)):
        context = str(prompt_cfg.get("competition_context") or "").strip()
        if context:
            content += f"\n\n대회 요약 기준:\n{context}"
    return content


def build_user_prompt(dialogue: str, config: Dict) -> str:
    prompt_cfg = config.get("prompt", {})
    parts = ["다음 대화를 한국어로 요약하세요.\n"]

    if bool(prompt_cfg.get("use_rouge_hint", True)):
        rouge_hint = str(prompt_cfg.get("rouge_hint") or "").strip()
        if rouge_hint:
            parts.append(f"평가 참고:\n{rouge_hint}\n")

    parts.append("작성 규칙:")
    parts.append(str(prompt_cfg.get("concise_policy") or "").strip())
    parts.append(
        f"가능하면 {int(prompt_cfg.get('target_char_min', 70))}~"
        f"{int(prompt_cfg.get('target_char_max', 115))}자 안에서 작성한다."
    )
    parts.append(f"{int(prompt_cfg.get('summary_max_sentences', 2))}문장을 넘기지 않는다.")
    parts.append("대화에 나온 사실만 사용하고 추측하거나 새 정보를 만들지 않는다.\n")

    parts.append("이름/화자 규칙:")
    parts.append(str(prompt_cfg.get("name_policy") or "").strip())

    return "\n".join([p for p in parts if p]) + f"\n\n대화:\n{dialogue}\n\n요약:"


def build_messages(dialogue: str, examples: List[Dict[str, str]], config: Dict) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": build_system_prompt(config)}]
    for example in examples:
        messages.append({"role": "user", "content": build_user_prompt(example["dialogue"], config)})
        messages.append({"role": "assistant", "content": example["summary"]})
    messages.append({"role": "user", "content": build_user_prompt(dialogue, config)})
    return messages


def load_static_examples(config: Dict) -> List[Dict[str, str]]:
    fnames = [str(x) for x in config.get("few_shot", {}).get("static_fnames", []) if str(x).strip()]
    if not fnames:
        return []

    train_df = pd.read_csv(Path(config["general"]["data_path"]) / "train.csv")
    order = {fname: idx for idx, fname in enumerate(fnames)}
    sampled = train_df[train_df["fname"].astype(str).isin(order)].copy()
    sampled["_order"] = sampled["fname"].astype(str).map(order)
    sampled = sampled.sort_values("_order")

    missing = [fname for fname in fnames if fname not in set(sampled["fname"].astype(str))]
    if missing:
        print(f"[WARN] missing static few-shot fnames: {missing}", file=sys.stderr)

    return [
        {
            "fname": str(row["fname"]),
            "dialogue": normalize_dialogue(row["dialogue"]),
            "summary": clean_summary(row["summary"], get_remove_tokens(config)),
        }
        for _, row in sampled.iterrows()
    ]


class DynamicFewShotSelector:
    def __init__(self, config: Dict) -> None:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise RuntimeError("Dynamic few-shot requires scikit-learn.") from exc

        self.config = config
        few_cfg = config.get("few_shot", {})
        self.count = int(few_cfg.get("dynamic_count", 0) or 0)
        self.fetch_k = max(int(few_cfg.get("fetch_k", 30)), self.count)

        train_df = pd.read_csv(Path(config["general"]["data_path"]) / "train.csv")
        train_df = train_df.dropna(subset=["dialogue", "summary"]).copy()
        train_df = train_df[train_df["dialogue"].astype(str).str.strip().ne("")]
        train_df = train_df[train_df["summary"].astype(str).str.strip().ne("")]
        self.train_df = train_df.reset_index(drop=True)

        ngram_min = int(few_cfg.get("ngram_min", 2))
        ngram_max = int(few_cfg.get("ngram_max", 5))
        self.vectorizer = TfidfVectorizer(
            analyzer=str(few_cfg.get("analyzer", "char_wb")),
            ngram_range=(ngram_min, ngram_max),
            min_df=int(few_cfg.get("min_df", 2)),
            max_features=int(few_cfg.get("max_features", 50000)),
            sublinear_tf=True,
            norm="l2",
        )
        self.matrix = self.vectorizer.fit_transform([normalize_dialogue(text) for text in self.train_df["dialogue"]])

    def select(self, dialogue: str) -> List[Dict[str, str]]:
        if self.count <= 0:
            return []
        query_vector = self.vectorizer.transform([normalize_dialogue(dialogue)])
        scores = self.matrix.dot(query_vector.T).toarray().ravel()
        top_indices = scores.argsort()[::-1][: self.fetch_k]

        examples = []
        for idx in top_indices:
            row = self.train_df.iloc[int(idx)]
            examples.append(
                {
                    "fname": str(row["fname"]),
                    "dialogue": normalize_dialogue(row["dialogue"]),
                    "summary": clean_summary(row["summary"], get_remove_tokens(self.config)),
                    "retrieval_score": float(scores[int(idx)]),
                }
            )
            if len(examples) >= self.count:
                break
        return examples


def merge_examples(static_examples: List[Dict[str, str]], dynamic_examples: List[Dict[str, str]], config: Dict):
    merged = []
    seen = set()
    for example in static_examples + dynamic_examples:
        key = example.get("fname") or f"{example['dialogue']}\n{example['summary']}"
        if key in seen:
            continue
        seen.add(key)
        merged.append(example)
    max_total = config.get("few_shot", {}).get("max_total")
    return merged[: int(max_total)] if max_total else merged


class RateLimiter:
    def __init__(self, requests_per_minute: Optional[float]) -> None:
        self.min_interval = 60.0 / float(requests_per_minute) if requests_per_minute else 0.0
        self.last_call = 0.0

    def wait(self) -> None:
        if self.min_interval > 0 and self.last_call > 0:
            wait_sec = self.min_interval - (time.monotonic() - self.last_call)
            if wait_sec > 0:
                time.sleep(wait_sec)
        self.last_call = time.monotonic()


def build_client(config: Dict):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install openai in the active environment.") from exc

    solar_cfg = config["solar"]
    load_env_file(solar_cfg.get("env_path"))
    env_name = solar_cfg.get("api_key_env", "UPSTAGE_API_KEY")
    api_key = solar_cfg.get("api_key") or os.getenv(env_name)
    if not api_key:
        raise RuntimeError(f"Solar API key is missing. Set {env_name} in root .env.")
    return OpenAI(api_key=api_key, base_url=solar_cfg["base_url"], timeout=float(solar_cfg.get("timeout", 60)))


def call_solar(client, messages: List[Dict[str, str]], config: Dict, limiter: RateLimiter) -> str:
    solar_cfg = config["solar"]
    kwargs = {
        "model": solar_cfg["model"],
        "messages": messages,
        "temperature": solar_cfg.get("temperature", 0.2),
        "top_p": solar_cfg.get("top_p", 0.3),
        "max_tokens": solar_cfg.get("max_tokens", 140),
    }
    max_retries = int(solar_cfg.get("max_retries", 5))
    base_delay = float(solar_cfg.get("retry_base_delay", 2.0))
    max_delay = float(solar_cfg.get("retry_max_delay", 60.0))
    for attempt in range(1, max_retries + 1):
        try:
            limiter.wait()
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if not content or not str(content).strip():
                raise RuntimeError("empty Solar response")
            return str(content)
        except Exception as exc:
            if attempt >= max_retries:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1))) + random.uniform(0, 1)
            print(f"[WARN] request failed {attempt}/{max_retries}: {exc}. retry in {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def load_checkpoint(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "fname" not in df.columns or "summary" not in df.columns:
        return {}
    return {
        str(row["fname"]): str(row["summary"])
        for _, row in df.iterrows()
        if not pd.isna(row["summary"]) and str(row["summary"]).strip()
    }


def save_predictions(source_df: pd.DataFrame, predictions: Dict[str, str], path: Path) -> None:
    ensure_dir(path.parent)
    rows = [{"fname": str(row["fname"]), "summary": predictions[str(row["fname"])]} for _, row in source_df.iterrows() if str(row["fname"]) in predictions]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def evaluate_dev(preds: List[str], labels: List[str], remove_tokens: Optional[Sequence[str]] = None) -> Dict[str, float]:
    from rouge import Rouge

    clean_preds = [clean_summary(pred, remove_tokens) or "empty" for pred in preds]
    clean_labels = [clean_summary(label, remove_tokens) or "empty" for label in labels]
    scores = Rouge().get_scores(clean_preds, clean_labels, avg=True)
    rouge1 = float(scores["rouge-1"]["f"])
    rouge2 = float(scores["rouge-2"]["f"])
    rouge_l = float(scores["rouge-l"]["f"])
    final_score = (rouge1 + rouge2 + rouge_l) / 3.0
    return {"rouge1": rouge1, "rouge2": rouge2, "rougeL": rouge_l, "final_score": final_score, "final_score_x100": final_score * 100.0}


def run_split(config: Dict, split: str, limit: Optional[int] = None, resume: Optional[bool] = None):
    solar_cfg = config["solar"]
    out_dir = Path(solar_cfg["result_path"])
    ensure_dir(out_dir)

    df = pd.read_csv(Path(config["general"]["data_path"]) / f"{split}.csv")
    if limit:
        df = df.head(int(limit)).copy()

    checkpoint_path = out_dir / f"solar_{split}_checkpoint.csv"
    predictions = load_checkpoint(checkpoint_path) if (solar_cfg.get("resume", True) if resume is None else resume) else {}
    static_examples = load_static_examples(config)
    selector = DynamicFewShotSelector(config)
    client = build_client(config)
    limiter = RateLimiter(solar_cfg.get("requests_per_minute"))
    checkpoint_every = int(solar_cfg.get("checkpoint_every", 20))

    print(f"[{split}] rows={len(df)}, already_done={sum(str(row['fname']) in predictions for _, row in df.iterrows())}")
    completed_since_save = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"solar-{split}"):
        fname = str(row["fname"])
        if fname in predictions and predictions[fname].strip():
            continue
        dialogue = normalize_dialogue(row["dialogue"])
        dynamic_examples = selector.select(dialogue)
        examples = merge_examples(static_examples, dynamic_examples, config)
        messages = build_messages(dialogue, examples, config)
        raw = call_solar(client, messages, config, limiter)
        predictions[fname] = clean_summary(raw, get_remove_tokens(config))
        completed_since_save += 1
        if checkpoint_every > 0 and completed_since_save >= checkpoint_every:
            save_predictions(df, predictions, checkpoint_path)
            completed_since_save = 0

    save_predictions(df, predictions, checkpoint_path)
    save_predictions(df, predictions, out_dir / f"solar_{split}_predictions_raw.csv")

    if split == "dev":
        labels = df["summary"].astype(str).tolist()
        preds = [predictions[str(fname)] for fname in df["fname"]]
        metrics = evaluate_dev(preds, labels, get_remove_tokens(config))
        with (out_dir / "solar_dev_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        pred_df = pd.DataFrame({"fname": df["fname"], "pred": preds, "label": labels})
        pred_df.to_csv(out_dir / "solar_dev_predictions.csv", index=False, encoding="utf-8-sig")
        print("[dev metrics]", metrics)
        return pred_df, metrics

    output = pd.DataFrame({"fname": df["fname"], "summary": [predictions[str(fname)] for fname in df["fname"]]})
    output.to_csv(out_dir / "solar_test_predictions.csv", index=False, encoding="utf-8-sig")
    sample_path = Path(config["general"]["data_path"]) / "sample_submission.csv"
    if sample_path.exists():
        submission = pd.read_csv(sample_path)
        if "fname" in submission.columns:
            mapping = dict(zip(output["fname"].astype(str), output["summary"].astype(str)))
            submission["summary"] = submission["fname"].astype(str).map(mapping).fillna("")
        elif "summary" in submission.columns:
            submission["summary"] = output["summary"].tolist()
        else:
            submission.iloc[:, 1] = output["summary"].tolist()
    else:
        submission = output
    submission.to_csv(out_dir / "submission.csv", index=False, encoding="utf-8-sig")
    print("saved", out_dir / "submission.csv")
    return output


def preview_prompt(config: Dict, split: str = "dev", idx: int = 0):
    df = pd.read_csv(Path(config["general"]["data_path"]) / f"{split}.csv")
    row = df.iloc[idx]
    dialogue = normalize_dialogue(row["dialogue"])
    static_examples = load_static_examples(config)
    selector = DynamicFewShotSelector(config)
    examples = merge_examples(static_examples, selector.select(dialogue), config)
    messages = build_messages(dialogue, examples, config)
    print("few-shot fnames:", [ex.get("fname") for ex in examples])
    print(json.dumps(messages, ensure_ascii=False, indent=2))
    return messages


def collect_metrics(result_path: Optional[str] = None) -> pd.DataFrame:
    base = Path(result_path) if result_path else Path(load_config()["solar"]["result_path"])
    metrics_path = base / "solar_dev_metrics.json"
    if not metrics_path.exists():
        return pd.DataFrame()
    with metrics_path.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.load(f)])


def run_meta(config: Dict) -> Dict:
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": config.get("_config_path"),
        "model": config["solar"].get("model"),
        "result_path": config["solar"].get("result_path"),
        "few_shot": config.get("few_shot", {}),
        "prompt": config.get("prompt", {}),
    }
