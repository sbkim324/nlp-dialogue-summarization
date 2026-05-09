# pko_t5_base_boost.py
# paust/pko-t5-base 기반 점수 상향판
# - dev 기준 generation tuning
# - multi-prompt + candidate rerank
# - #Person 토큰 보존 강화
# - train/dev/test 안정 실행
# - 3090 단일 GPU 기준

import os
import re
import gc
import sys
import math
import json
import random
import argparse
import subprocess
import importlib
from pathlib import Path
from collections import Counter

# =========================================================
# 0. 패키지 자동 설치
# =========================================================
def ensure_packages():
    pkg_map = {
        "numpy": "numpy",
        "pandas": "pandas",
        "tqdm": "tqdm",
        "torch": "torch",
        "transformers": "transformers==4.36.2",
        "tokenizers": "tokenizers==0.15.2",
        "accelerate": "accelerate==0.26.1",
        "evaluate": "evaluate==0.4.1",
        "sentencepiece": "sentencepiece",
        "rouge_score": "rouge-score",
        "absl": "absl-py",
        "sklearn": "scikit-learn",
    }

    missing = []
    for mod in pkg_map:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)

    if not missing:
        return

    print(f"⚙️ 누락 패키지 설치: {missing}")

    in_venv = (
        hasattr(sys, "real_prefix")
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
    )

    base_cmd = [sys.executable, "-m", "pip", "install", "-q"]
    if not in_venv:
        base_cmd.append("--user")

    for mod in missing:
        pkg = pkg_map[mod]
        r = subprocess.run(base_cmd + [pkg], capture_output=True, text=True)
        if r.returncode != 0:
            r2 = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", pkg],
                capture_output=True,
                text=True,
            )
            if r2.returncode != 0:
                raise RuntimeError(f"패키지 설치 실패: {pkg}\n{r2.stderr}")

    importlib.invalidate_caches()
    print("✅ 패키지 설치 완료")


ensure_packages()

# =========================================================
# 1. 인자
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../data")
    p.add_argument("--output_dir", type=str, default="./outputs_boost")
    p.add_argument("--submit_path", type=str, default="./submission.csv")
    p.add_argument("--model_name", type=str, default="paust/pko-t5-base")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=7e-5)

    p.add_argument("--max_input", type=int, default=640)
    p.add_argument("--max_target", type=int, default=128)

    p.add_argument("--infer_batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--no_tune_generation", action="store_true")
    return p.parse_args()


ARGS = parse_args()

# =========================================================
# 2. 설정
# =========================================================
DATA_DIR = Path(ARGS.data_dir).resolve()
TRAIN_PATH = DATA_DIR / "train.csv"
DEV_PATH = DATA_DIR / "dev.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

OUTPUT_DIR = Path(ARGS.output_dir).resolve()
BEST_MODEL_DIR = OUTPUT_DIR / "best_model"
SUBMIT_PATH = Path(ARGS.submit_path).resolve()
GEN_CFG_PATH = OUTPUT_DIR / "best_generation_config.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUBMIT_PATH.parent.mkdir(parents=True, exist_ok=True)

MODEL_NAME = ARGS.model_name
MAX_INPUT_LEN = ARGS.max_input
MAX_TARGET_LEN = ARGS.max_target
TRAIN_BATCH = ARGS.batch_size
EVAL_BATCH = max(ARGS.batch_size, 8)
INFER_BATCH = ARGS.infer_batch
GRAD_ACCUM = ARGS.grad_accum
NUM_EPOCHS = ARGS.epochs
LEARNING_RATE = ARGS.lr
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.08
LOGGING_STEPS = 50
EVAL_STEPS = 200
SEED = ARGS.seed

SPECIAL_TOKENS = [
    "#Person1#", "#Person2#", "#Person3#", "#Person4#",
    "#Person5#", "#Person6#", "#Person7#",
    "#PhoneNumber#", "#Address#", "#PassportNumber#",
    "#Email#", "#SSN#", "#CardNumber#", "#DateOfBirth#",
]

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "warning")

# =========================================================
# 3. import
# =========================================================
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)

import evaluate

# =========================================================
# 4. 시드 / 디바이스
# =========================================================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()

print("=" * 70)
print(f"🖥️ Device      : {device}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU            : {props.name}")
    print(f"VRAM           : {props.total_memory / 1e9:.1f} GB")
print(f"📦 Model       : {MODEL_NAME}")
print(f"📂 Data dir    : {DATA_DIR}")
print(f"💾 Output dir  : {OUTPUT_DIR}")
print(f"📄 Submit path : {SUBMIT_PATH}")
print("=" * 70)

# =========================================================
# 5. 데이터 로드
# =========================================================
assert TRAIN_PATH.exists(), f"❌ train.csv 없음: {TRAIN_PATH}"
assert TEST_PATH.exists(), f"❌ test.csv 없음: {TEST_PATH}"

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

if DEV_PATH.exists():
    dev_df = pd.read_csv(DEV_PATH)
    print(f"✅ dev.csv 발견: {len(dev_df):,}")
else:
    dev_df = None
    print("⚠️ dev.csv 없음 → generation tuning 없이 진행")

for col in ["dialogue", "summary"]:
    assert col in train_df.columns, f"❌ train.csv에 '{col}' 컬럼 없음"
for col in ["fname", "dialogue"]:
    assert col in test_df.columns, f"❌ test.csv에 '{col}' 컬럼 없음"

# =========================================================
# 6. 전처리
# =========================================================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u200b", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_summary(text):
    text = clean_text(text)
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    return text

train_df["dialogue"] = train_df["dialogue"].apply(clean_text)
train_df["summary"] = train_df["summary"].apply(normalize_summary)
test_df["dialogue"] = test_df["dialogue"].apply(clean_text)

if dev_df is not None:
    dev_df["dialogue"] = dev_df["dialogue"].apply(clean_text)
    if "summary" in dev_df.columns:
        dev_df["summary"] = dev_df["summary"].apply(normalize_summary)

# 중복 제거: 같은 dialogue-summary 완전 중복 제거
before_len = len(train_df)
train_df = train_df.drop_duplicates(subset=["dialogue", "summary"]).reset_index(drop=True)
print(f"🧹 train 중복 제거: {before_len:,} -> {len(train_df):,}")

# =========================================================
# 7. 프롬프트
# =========================================================
REAL_NAME_PATTERNS = [
    r"(Mr|Mrs|Ms|Miss|Dr|Prof)\.\s*[A-Z]",
    r"제\s*이름은\s*\S+",
    r"저는\s+[A-Z가-힣]\S*\s*(이에요|예요|입니다|이야|라고\s*해요)",
    r"이름이\s+\S+\s*(이에요|예요|입니다)",
]

def has_real_name(dialogue: str) -> bool:
    if not isinstance(dialogue, str):
        return False
    return any(re.search(pat, dialogue) for pat in REAL_NAME_PATTERNS)

def dialogue_len_bucket(dialogue: str) -> str:
    n = len(dialogue)
    if n < 200:
        return "short"
    elif n < 500:
        return "medium"
    return "long"

PROMPT_TEMPLATES = {
    "short": [
        "다음 대화를 한 문장으로 간결하게 요약하세요.",
        "다음 대화의 핵심만 짧게 요약하세요.",
    ],
    "medium": [
        "다음 대화를 간결하고 핵심적으로 요약하세요.",
        "다음 대화의 주요 내용을 자연스럽게 요약하세요.",
    ],
    "long": [
        "다음 대화에서 중요한 사건, 요청, 결정사항 중심으로 요약하세요.",
        "다음 긴 대화의 핵심 내용을 빠짐없이 간결하게 요약하세요.",
    ]
}

def build_input(dialogue: str, template_idx: int = 0) -> str:
    bucket = dialogue_len_bucket(dialogue)
    instruction = PROMPT_TEMPLATES[bucket][template_idx % len(PROMPT_TEMPLATES[bucket])]

    if not has_real_name(dialogue):
        instruction += " 화자를 언급할 때는 #Person1#, #Person2# 같은 토큰을 그대로 사용하세요."

    return f"요약: {instruction}\n\n대화:\n{dialogue}\n\n요약:"

# 학습은 프롬프트 증강
train_inputs = []
train_targets = []
for dlg, summ in zip(train_df["dialogue"].tolist(), train_df["summary"].tolist()):
    n_templates = len(PROMPT_TEMPLATES[dialogue_len_bucket(dlg)])
    for tidx in range(n_templates):
        train_inputs.append(build_input(dlg, tidx))
        train_targets.append(summ)

if dev_df is not None and "summary" in dev_df.columns:
    dev_inputs = dev_df["dialogue"].apply(lambda x: build_input(x, 0)).tolist()
    dev_targets = dev_df["summary"].tolist()
else:
    dev_inputs = []
    dev_targets = None

test_inputs_prompt0 = test_df["dialogue"].apply(lambda x: build_input(x, 0)).tolist()
test_inputs_prompt1 = test_df["dialogue"].apply(lambda x: build_input(x, 1)).tolist()

print(f"📌 train 원본 수: {len(train_df):,}")
print(f"📌 train 증강 후: {len(train_inputs):,}")

# =========================================================
# 8. 토크나이저
# =========================================================
print(f"🔄 Tokenizer 로드: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
added_count = tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
print(f"✅ Tokenizer vocab={len(tokenizer):,}, added_special={added_count}")

# =========================================================
# 9. Dataset
# =========================================================
class DialogueSummaryDataset(Dataset):
    def __init__(self, input_texts, target_texts=None):
        self.input_texts = input_texts
        self.target_texts = target_texts

    def __len__(self):
        return len(self.input_texts)

    def __getitem__(self, idx):
        model_inputs = tokenizer(
            self.input_texts[idx],
            max_length=MAX_INPUT_LEN,
            truncation=True,
            padding=False,
        )

        if self.target_texts is not None:
            labels = tokenizer(
                text_target=self.target_texts[idx],
                max_length=MAX_TARGET_LEN,
                truncation=True,
                padding=False,
            )
            model_inputs["labels"] = labels["input_ids"]

        return model_inputs

train_dataset = DialogueSummaryDataset(train_inputs, train_targets)
dev_dataset = DialogueSummaryDataset(dev_inputs, dev_targets) if dev_targets is not None else None
test_dataset_prompt0 = DialogueSummaryDataset(test_inputs_prompt0, None)
test_dataset_prompt1 = DialogueSummaryDataset(test_inputs_prompt1, None)

# =========================================================
# 10. metric
# =========================================================
rouge_metric = evaluate.load("rouge")

def decode_keep_person_tokens(token_ids_batch):
    decoded = tokenizer.batch_decode(token_ids_batch, skip_special_tokens=False)

    removable = {
        tok for tok in [
            tokenizer.pad_token,
            tokenizer.eos_token,
            tokenizer.bos_token,
            tokenizer.sep_token,
            tokenizer.cls_token,
        ] if tok is not None
    }

    cleaned = []
    for text in decoded:
        for tok in removable:
            text = text.replace(tok, " ")
        text = re.sub(r"<extra_id_\d+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        cleaned.append(text)
    return cleaned

def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    if isinstance(predictions, tuple):
        predictions = predictions[0]

    predictions = np.array(predictions)
    labels = np.array(labels)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    predictions = predictions.astype(np.int32)
    labels = labels.astype(np.int32)

    predictions = np.where(predictions < 0, pad_id, predictions)
    predictions = np.clip(predictions, 0, len(tokenizer) - 1)
    labels = np.where(labels == -100, pad_id, labels)

    decoded_preds = decode_keep_person_tokens(predictions)
    decoded_labels = decode_keep_person_tokens(labels)

    result = rouge_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=False,
        tokenizer=lambda x: list(x),
    )

    r1 = float(result["rouge1"]) * 100
    r2 = float(result["rouge2"]) * 100
    rL = float(result["rougeL"]) * 100
    return {
        "rouge1": round(r1, 4),
        "rouge2": round(r2, 4),
        "rougeL": round(rL, 4),
        "rouge_total": round(r1 + r2 + rL, 4),
    }

def rouge_total_score(preds, refs):
    result = rouge_metric.compute(
        predictions=preds,
        references=refs,
        use_stemmer=False,
        tokenizer=lambda x: list(x),
    )
    return (
        float(result["rouge1"]) * 100
        + float(result["rouge2"]) * 100
        + float(result["rougeL"]) * 100
    )

# =========================================================
# 11. 유틸 / 모델
# =========================================================
def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

def load_model(model_path_or_name):
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path_or_name,
        low_cpu_mem_usage=True,
    )

    if len(tokenizer) != model.config.vocab_size:
        old_vocab = model.config.vocab_size
        model.resize_token_embeddings(len(tokenizer))
        print(f"🔧 embedding resized: {old_vocab} -> {len(tokenizer)}")

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return model

def build_training_args(has_eval: bool):
    common = dict(
        output_dir=str(OUTPUT_DIR),
        overwrite_output_dir=True,
        per_device_train_batch_size=TRAIN_BATCH,
        per_device_eval_batch_size=EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,
        logging_dir=str(OUTPUT_DIR / "logs"),
        report_to="none",
        fp16=USE_FP16,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        seed=SEED,
        save_total_limit=2,
    )

    if has_eval:
        return Seq2SeqTrainingArguments(
            evaluation_strategy="steps",
            eval_steps=EVAL_STEPS,
            save_strategy="steps",
            save_steps=EVAL_STEPS,
            load_best_model_at_end=True,
            metric_for_best_model="rouge_total",
            greater_is_better=True,
            predict_with_generate=True,
            generation_max_length=MAX_TARGET_LEN,
            generation_num_beams=4,
            **common,
        )
    else:
        return Seq2SeqTrainingArguments(
            evaluation_strategy="no",
            save_strategy="epoch",
            load_best_model_at_end=False,
            predict_with_generate=False,
            **common,
        )

# =========================================================
# 12. 학습
# =========================================================
if not ARGS.skip_train:
    print("=" * 70)
    print("🚀 학습 시작")
    print("=" * 70)

    clear_memory()
    model = load_model(MODEL_NAME)

    has_eval = dev_dataset is not None
    training_args = build_training_args(has_eval)

    callbacks = [EarlyStoppingCallback(early_stopping_patience=3)] if has_eval else []

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset if has_eval else None,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        compute_metrics=compute_metrics if has_eval else None,
        callbacks=callbacks,
    )

    train_result = trainer.train()
    print(
        f"✅ 학습 완료 | runtime={train_result.metrics.get('train_runtime', 0):.0f}s "
        f"| samples/sec={train_result.metrics.get('train_samples_per_second', 0):.2f}"
    )

    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(BEST_MODEL_DIR))
    inference_model = trainer.model

    if has_eval:
        print("📊 Dev 평가")
        final_eval = trainer.evaluate()
        for k, v in final_eval.items():
            if isinstance(v, (int, float)):
                print(f"   {k:25s}: {v:.4f}")
else:
    print("⏭️ 학습 스킵 → 저장된 모델 로드")
    assert BEST_MODEL_DIR.exists(), f"❌ best_model 없음: {BEST_MODEL_DIR}"
    clear_memory()
    inference_model = AutoModelForSeq2SeqLM.from_pretrained(
        str(BEST_MODEL_DIR),
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(BEST_MODEL_DIR), use_fast=False)

# =========================================================
# 13. 후처리 / scoring helper
# =========================================================
def strip_model_special_tokens(text: str) -> str:
    if not isinstance(text, str):
        return ""
    for tok in [tokenizer.pad_token, tokenizer.eos_token, tokenizer.bos_token, tokenizer.sep_token, tokenizer.cls_token]:
        if tok:
            text = text.replace(tok, " ")
    text = re.sub(r"<extra_id_\d+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_persons(dialogue: str):
    found = []
    seen = set()
    for m in re.findall(r"#Person\d+#", dialogue or ""):
        if m not in seen:
            found.append(m)
            seen.add(m)
    return found

def postprocess_summary(summary: str, dialogue: str) -> str:
    summary = strip_model_special_tokens(summary)
    summary = normalize_summary(summary)

    persons = extract_persons(dialogue)

    if not summary.strip():
        return f"{persons[0]}가 대화를 나눈다." if persons else ""

    if has_real_name(dialogue):
        return summary

    # 토큰이 대화에 없는데 요약에 들어갔으면 제거
    used = re.findall(r"#Person\d+#", summary)
    for p in used:
        if p not in persons:
            summary = summary.replace(p, persons[0] if persons else "")

    if persons and not re.search(r"#Person\d+#", summary):
        first = persons[0]
        summary = re.sub(r"^그(는|가|의|에게|와)\s*", f"{first}\\1 ", summary)
        summary = re.sub(r"^그녀(는|가|의|에게|와)\s*", f"{first}\\1 ", summary)
        summary = re.sub(r"^이\s*사람(은|이|의)\s*", f"{first}\\1 ", summary)
        summary = re.sub(r"^화자(는|가)\s*", f"{first}\\1 ", summary)

    summary = re.sub(r"\s+", " ", summary).strip()
    return summary

def repetition_penalty_heuristic(text: str) -> float:
    chars = list(text.replace(" ", ""))
    if len(chars) <= 1:
        return 0.0
    cnt = Counter(chars)
    rep = sum(v - 1 for v in cnt.values() if v >= 3)
    return rep / max(1, len(chars))

def candidate_score(summary: str, dialogue: str) -> float:
    score = 0.0
    s = summary.strip()
    if not s:
        return -999.0

    # 길이 적정성
    n = len(s)
    if 25 <= n <= 90:
        score += 2.0
    elif 15 <= n <= 120:
        score += 1.0
    else:
        score -= 1.0

    # Person 토큰 일관성
    persons = extract_persons(dialogue)
    if persons:
        used = re.findall(r"#Person\d+#", s)
        if used:
            if all(u in persons for u in used):
                score += 1.5
            else:
                score -= 2.0

    # 반복 패널티
    score -= repetition_penalty_heuristic(s) * 5.0

    # 문장 완결성 약간 보상
    if s.endswith(("다.", "요.", "함.", "했다.", "이다.")):
        score += 0.5

    return score

# =========================================================
# 14. 생성
# =========================================================
@torch.no_grad()
def generate_summaries(model, dataset, generation_config, batch_size=8):
    model.eval()
    model.to(device)
    preds = []

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    for batch in tqdm(loader, total=len(loader), leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=generation_config["max_new_tokens"],
            num_beams=generation_config["num_beams"],
            length_penalty=generation_config["length_penalty"],
            no_repeat_ngram_size=generation_config["no_repeat_ngram_size"],
            early_stopping=True,
        )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=False)
        decoded = [strip_model_special_tokens(x) for x in decoded]
        preds.extend(decoded)

    return preds

def generate_dev_predictions(model, dev_inputs, generation_config):
    dev_ds = DialogueSummaryDataset(dev_inputs, None)
    preds = generate_summaries(model, dev_ds, generation_config, batch_size=INFER_BATCH)
    preds = [
        postprocess_summary(p, d)
        for p, d in zip(preds, dev_df["dialogue"].tolist())
    ]
    return preds

# =========================================================
# 15. generation config 탐색
# =========================================================
DEFAULT_GEN_CFG = {
    "max_new_tokens": 96,
    "num_beams": 4,
    "length_penalty": 1.0,
    "no_repeat_ngram_size": 3,
}

best_gen_cfg = DEFAULT_GEN_CFG.copy()

if (dev_df is not None) and ("summary" in dev_df.columns) and (not ARGS.no_tune_generation):
    print("=" * 70)
    print("🔬 generation config tuning 시작")
    print("=" * 70)

    search_space = [
        {"max_new_tokens": 72, "num_beams": 4, "length_penalty": 0.9, "no_repeat_ngram_size": 3},
        {"max_new_tokens": 80, "num_beams": 4, "length_penalty": 1.0, "no_repeat_ngram_size": 3},
        {"max_new_tokens": 96, "num_beams": 4, "length_penalty": 1.0, "no_repeat_ngram_size": 3},
        {"max_new_tokens": 96, "num_beams": 5, "length_penalty": 1.1, "no_repeat_ngram_size": 3},
        {"max_new_tokens": 110, "num_beams": 5, "length_penalty": 1.0, "no_repeat_ngram_size": 4},
        {"max_new_tokens": 128, "num_beams": 6, "length_penalty": 1.15, "no_repeat_ngram_size": 3},
    ]

    refs = dev_df["summary"].tolist()
    best_score = -1.0

    for cfg in search_space:
        print(f"시험 중: {cfg}")
        preds = generate_dev_predictions(inference_model, dev_inputs, cfg)
        score = rouge_total_score(preds, refs)
        print(f"   -> dev rouge_total = {score:.4f}")

        if score > best_score:
            best_score = score
            best_gen_cfg = cfg.copy()

    with open(GEN_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(best_gen_cfg, f, ensure_ascii=False, indent=2)

    print(f"✅ best generation config: {best_gen_cfg}")
    print(f"✅ best dev rouge_total   : {best_score:.4f}")

elif GEN_CFG_PATH.exists():
    with open(GEN_CFG_PATH, "r", encoding="utf-8") as f:
        best_gen_cfg = json.load(f)

print(f"📌 사용할 generation config: {best_gen_cfg}")

# =========================================================
# 16. multi-prompt inference + rerank
# =========================================================
inference_model.config.use_cache = True
try:
    inference_model.gradient_checkpointing_disable()
except Exception:
    pass

print("=" * 70)
print("📝 테스트 추론 시작")
print("=" * 70)

preds_prompt0 = generate_summaries(
    inference_model,
    test_dataset_prompt0,
    best_gen_cfg,
    batch_size=INFER_BATCH,
)

preds_prompt1 = generate_summaries(
    inference_model,
    test_dataset_prompt1,
    best_gen_cfg,
    batch_size=INFER_BATCH,
)

final_predictions = []
for dlg, p0, p1 in zip(test_df["dialogue"].tolist(), preds_prompt0, preds_prompt1):
    cands = [
        postprocess_summary(p0, dlg),
        postprocess_summary(p1, dlg),
    ]
    cands = list(dict.fromkeys([c for c in cands if c.strip()]))

    if not cands:
        final_predictions.append("")
        continue

    best_cand = max(cands, key=lambda x: candidate_score(x, dlg))
    final_predictions.append(best_cand)

person_before = sum(1 for x in preds_prompt0 if re.search(r"#Person\d+#", x or ""))
person_after = sum(1 for x in final_predictions if re.search(r"#Person\d+#", x or ""))

print(f"🔧 Person 토큰 포함 수: {person_before} -> {person_after}")

# =========================================================
# 17. 제출 파일
# =========================================================
fname_to_summary = dict(zip(test_df["fname"], final_predictions))

if SAMPLE_SUB_PATH.exists():
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    sample_sub = sample_sub.loc[:, ~sample_sub.columns.str.match(r"^Unnamed")]
    assert "fname" in sample_sub.columns, "❌ sample_submission.csv에 fname 컬럼 없음"
    fname_order = sample_sub["fname"].tolist()
else:
    fname_order = test_df["fname"].tolist()

submission = pd.DataFrame({
    "fname": fname_order,
    "summary": [fname_to_summary.get(fn, "") for fn in fname_order],
})

submission.to_csv(SUBMIT_PATH, index=False, encoding="utf-8-sig")

print("=" * 70)
print("📋 SUBMISSION CHECK")
print("=" * 70)
print(f"경로          : {SUBMIT_PATH}")
print(f"행 수         : {len(submission):,}")
print(f"결측값 수     : {int(submission.isnull().sum().sum())}")
print(f"빈 요약문 수  : {int((submission['summary'].fillna('') == '').sum())}")

lengths = submission["summary"].fillna("").astype(str).str.len()
print(f"평균 길이     : {lengths.mean():.1f}")
print(f"최소 길이     : {lengths.min()}")
print(f"최대 길이     : {lengths.max()}")

assert len(submission) == len(test_df), "❌ 제출 행 수 불일치"
assert list(submission.columns) == ["fname", "summary"], "❌ 제출 컬럼 형식 불일치"
assert submission.isnull().sum().sum() == 0, "❌ 결측값 존재"

print("[샘플 5개]")
print(submission.head(5).to_string(index=False))
print("=" * 70)
print("🎉 완료")
print(f"📁 모델 저장: {BEST_MODEL_DIR}")
print(f"📄 제출 파일: {SUBMIT_PATH}")
