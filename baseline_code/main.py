import argparse
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, BartConfig, BartForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments

from utils import (
    apply_remove_tokens,
    ensure_dir,
    evaluate_summaries,
    save_generic_metrics,
    save_metrics,
    save_preview,
    set_seed,
)


class Preprocess:
    def __init__(self, bos_token: str, eos_token: str) -> None:
        self.bos_token = bos_token
        self.eos_token = eos_token

    @staticmethod
    def make_set_as_df(file_path: str, is_train: bool = True) -> pd.DataFrame:
        df = pd.read_csv(file_path)
        if is_train:
            return df[["fname", "dialogue", "summary"]]
        return df[["fname", "dialogue"]]

    def make_input(self, dataset: pd.DataFrame, is_test: bool = False):
        if is_test:
            encoder_input = dataset["dialogue"]
            decoder_input = [self.bos_token] * len(dataset["dialogue"])
            return encoder_input.tolist(), list(decoder_input)

        encoder_input = dataset["dialogue"]
        decoder_input = dataset["summary"].apply(lambda x: self.bos_token + str(x))
        decoder_output = dataset["summary"].apply(lambda x: str(x) + self.eos_token)
        return encoder_input.tolist(), decoder_input.tolist(), decoder_output.tolist()


class DatasetForTrain(Dataset):
    def __init__(self, encoder_input, decoder_input, labels, length: int):
        self.encoder_input = encoder_input
        self.decoder_input = decoder_input
        self.labels = labels
        self.length = length

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encoder_input.items()}
        item2 = {key: val[idx].clone().detach() for key, val in self.decoder_input.items()}
        item2["decoder_input_ids"] = item2["input_ids"]
        item2["decoder_attention_mask"] = item2["attention_mask"]
        item2.pop("input_ids")
        item2.pop("attention_mask")
        item.update(item2)
        item["labels"] = self.labels["input_ids"][idx]
        return item

    def __len__(self):
        return self.length


class DatasetForVal(Dataset):
    def __init__(self, encoder_input, decoder_input, labels, length: int):
        self.encoder_input = encoder_input
        self.decoder_input = decoder_input
        self.labels = labels
        self.length = length

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encoder_input.items()}
        item2 = {key: val[idx].clone().detach() for key, val in self.decoder_input.items()}
        item2["decoder_input_ids"] = item2["input_ids"]
        item2["decoder_attention_mask"] = item2["attention_mask"]
        item2.pop("input_ids")
        item2.pop("attention_mask")
        item.update(item2)
        item["labels"] = self.labels["input_ids"][idx]
        return item

    def __len__(self):
        return self.length


class DatasetForInference(Dataset):
    def __init__(self, encoder_input, sample_ids, length: int):
        self.encoder_input = encoder_input
        self.sample_ids = sample_ids
        self.length = length

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encoder_input.items()}
        item["ID"] = self.sample_ids[idx]
        return item

    def __len__(self):
        return self.length


def load_config(config_path: str):
    candidate_path = config_path
    if not os.path.isabs(candidate_path) and not os.path.exists(candidate_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        script_relative = os.path.join(script_dir, config_path)
        if os.path.exists(script_relative):
            candidate_path = script_relative

    with open(candidate_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config_dir = os.path.dirname(os.path.abspath(candidate_path))

    def _resolve(path: str) -> str:
        if not path:
            return path
        if os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(config_dir, path))

    config["general"]["data_path"] = _resolve(config["general"]["data_path"])
    config["general"]["output_dir"] = _resolve(config["general"]["output_dir"])
    config["inference"]["result_path"] = _resolve(config["inference"]["result_path"])

    ckt_path = config["inference"].get("ckt_path", "")
    if ckt_path:
        config["inference"]["ckt_path"] = _resolve(ckt_path)
    return config


def load_tokenizer_and_model_for_train(config, device):
    model_name = config["general"]["model_name"]
    bart_config = BartConfig().from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name, config=bart_config)

    special_tokens_dict = {"additional_special_tokens": config["tokenizer"]["special_tokens"]}
    tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    return model, tokenizer


def load_tokenizer_and_model_for_eval(config, device, load_path: str):
    has_tokenizer_files = os.path.isdir(load_path) and os.path.exists(os.path.join(load_path, "tokenizer_config.json"))

    if has_tokenizer_files:
        tokenizer = AutoTokenizer.from_pretrained(load_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["general"]["model_name"])
        tokenizer.add_special_tokens({"additional_special_tokens": config["tokenizer"]["special_tokens"]})

    model = BartForConditionalGeneration.from_pretrained(load_path)

    if model.get_input_embeddings().weight.size(0) != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
        print(
            "[WARN] Embedding size mismatch detected while loading. "
            f"Resized embeddings to tokenizer length={len(tokenizer)}"
        )

    model.to(device)
    return model, tokenizer


def resolve_eval_model_path(config) -> str:
    ckt_path = config["inference"].get("ckt_path", "")
    best_model_path = os.path.join(config["general"]["output_dir"], "best_model")

    if ckt_path and ckt_path != "model ckt path":
        return ckt_path
    if os.path.isdir(best_model_path):
        return best_model_path
    return config["general"]["model_name"]


def prepare_train_dataset(config, preprocessor: Preprocess, tokenizer):
    data_path = config["general"]["data_path"]
    train_data = preprocessor.make_set_as_df(os.path.join(data_path, "train.csv"))
    val_data = preprocessor.make_set_as_df(os.path.join(data_path, "dev.csv"))

    encoder_input_train, decoder_input_train, decoder_output_train = preprocessor.make_input(train_data)
    encoder_input_val, decoder_input_val, decoder_output_val = preprocessor.make_input(val_data)

    tokenized_encoder_inputs = tokenizer(
        encoder_input_train,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["encoder_max_len"],
        return_token_type_ids=False,
    )
    tokenized_decoder_inputs = tokenizer(
        decoder_input_train,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["decoder_max_len"],
        return_token_type_ids=False,
    )
    tokenized_decoder_outputs = tokenizer(
        decoder_output_train,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["decoder_max_len"],
        return_token_type_ids=False,
    )
    train_inputs_dataset = DatasetForTrain(
        tokenized_encoder_inputs, tokenized_decoder_inputs, tokenized_decoder_outputs, len(encoder_input_train)
    )

    val_tokenized_encoder_inputs = tokenizer(
        encoder_input_val,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["encoder_max_len"],
        return_token_type_ids=False,
    )
    val_tokenized_decoder_inputs = tokenizer(
        decoder_input_val,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["decoder_max_len"],
        return_token_type_ids=False,
    )
    val_tokenized_decoder_outputs = tokenizer(
        decoder_output_val,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["decoder_max_len"],
        return_token_type_ids=False,
    )
    val_inputs_dataset = DatasetForVal(
        val_tokenized_encoder_inputs, val_tokenized_decoder_inputs, val_tokenized_decoder_outputs, len(encoder_input_val)
    )
    return train_inputs_dataset, val_inputs_dataset


def _trainer_metrics_factory(config, tokenizer):
    def _compute(pred):
        predictions = pred.predictions
        labels = pred.label_ids
        predictions[predictions == -100] = tokenizer.pad_token_id
        labels[labels == -100] = tokenizer.pad_token_id

        decoded_preds = tokenizer.batch_decode(predictions, clean_up_tokenization_spaces=True)
        decoded_labels = tokenizer.batch_decode(labels, clean_up_tokenization_spaces=True)
        return evaluate_summaries(decoded_preds, decoded_labels, config["inference"]["remove_tokens"])

    return _compute


def load_trainer_for_train(config, model, tokenizer, train_dataset, val_dataset):
    use_wandb = bool(config["training"].get("use_wandb", False))
    report_to = config["training"].get("report_to", "none") if use_wandb else "none"

    metric_for_best_model = config["training"].get("metric_for_best_model")
    greater_is_better = config["training"].get("greater_is_better")

    training_kwargs = dict(
        output_dir=config["general"]["output_dir"],
        overwrite_output_dir=config["training"]["overwrite_output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        learning_rate=config["training"]["learning_rate"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],
        warmup_ratio=config["training"]["warmup_ratio"],
        weight_decay=config["training"]["weight_decay"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        optim=config["training"]["optim"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        evaluation_strategy=config["training"]["evaluation_strategy"],
        save_strategy=config["training"]["save_strategy"],
        save_total_limit=config["training"]["save_total_limit"],
        fp16=config["training"]["fp16"],
        load_best_model_at_end=config["training"]["load_best_model_at_end"],
        seed=config["training"]["seed"],
        logging_dir=config["training"]["logging_dir"],
        logging_strategy=config["training"]["logging_strategy"],
        predict_with_generate=config["training"]["predict_with_generate"],
        generation_max_length=config["training"]["generation_max_length"],
        do_train=config["training"]["do_train"],
        do_eval=config["training"]["do_eval"],
        report_to=report_to,
    )
    if metric_for_best_model not in (None, "", "auto"):
        training_kwargs["metric_for_best_model"] = metric_for_best_model
    if greater_is_better is not None:
        training_kwargs["greater_is_better"] = bool(greater_is_better)

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    if use_wandb:
        import wandb

        wandb.init(
            entity=config["wandb"]["entity"],
            project=config["wandb"]["project"],
            name=config["wandb"]["name"],
        )
        os.environ["WANDB_LOG_MODEL"] = "true"
        os.environ["WANDB_WATCH"] = "false"

    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=_trainer_metrics_factory(config, tokenizer),
    )


def _generate_from_dialogues(
    dialogues: List[str],
    sample_ids: List[str],
    model,
    tokenizer,
    config,
    device,
) -> List[str]:
    tokenized = tokenizer(
        dialogues,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        truncation=True,
        max_length=config["tokenizer"]["encoder_max_len"],
        return_token_type_ids=False,
    )
    dataset = DatasetForInference(tokenized, sample_ids, len(dialogues))
    dataloader = DataLoader(dataset, batch_size=config["inference"]["batch_size"])

    summary = []
    model.eval()
    with torch.no_grad():
        for item in tqdm(dataloader):
            generated_ids = model.generate(
                input_ids=item["input_ids"].to(device),
                attention_mask=item["attention_mask"].to(device),
                no_repeat_ngram_size=config["inference"]["no_repeat_ngram_size"],
                early_stopping=config["inference"]["early_stopping"],
                max_length=config["inference"]["generate_max_length"],
                num_beams=config["inference"]["num_beams"],
            )
            summary.extend(tokenizer.batch_decode(generated_ids, clean_up_tokenization_spaces=True))

    return apply_remove_tokens(summary, config["inference"]["remove_tokens"])


def run_dev_evaluation(
    config,
    model,
    tokenizer,
    device,
    source_tag: str,
    prefix: str,
) -> Dict[str, float]:
    print(f"[DEV EVAL] source={source_tag}")
    dev_path = os.path.join(config["general"]["data_path"], "dev.csv")
    dev_df = pd.read_csv(dev_path)

    preds = _generate_from_dialogues(
        dialogues=dev_df["dialogue"].tolist(),
        sample_ids=dev_df["fname"].tolist(),
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device,
    )
    labels = dev_df["summary"].astype(str).tolist()
    metrics = evaluate_summaries(preds, labels, config["inference"]["remove_tokens"])

    result_dir = config["inference"]["result_path"]
    save_metrics(metrics, result_dir, prefix=prefix)
    save_preview(preds, labels, result_dir, fnames=dev_df["fname"].tolist(), num_samples=5, prefix=prefix)
    print(f"[DEV EVAL] metrics ({source_tag}): {metrics}")
    return metrics


def run_test_inference(config, model, tokenizer, device, source_tag: str):
    print(f"[TEST INFER] source={source_tag}")
    test_path = os.path.join(config["general"]["data_path"], "test.csv")
    test_df = pd.read_csv(test_path)
    preds = _generate_from_dialogues(
        dialogues=test_df["dialogue"].tolist(),
        sample_ids=test_df["fname"].tolist(),
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device,
    )

    result_dir = config["inference"]["result_path"]
    ensure_dir(result_dir)
    output = pd.DataFrame({"fname": test_df["fname"], "summary": preds})
    output_path = os.path.join(result_dir, "output.csv")
    output.to_csv(output_path, index=False, encoding="utf-8-sig")

    submission_path = os.path.join(config["general"]["data_path"], "sample_submission.csv")
    if os.path.exists(submission_path):
        sub_df = pd.read_csv(submission_path)
        if "summary" in sub_df.columns:
            sub_df["summary"] = preds
        elif len(sub_df.columns) >= 2:
            sub_df.iloc[:, 1] = preds
        sub_output_path = os.path.join(result_dir, "submission.csv")
        sub_df.to_csv(sub_output_path, index=False, encoding="utf-8-sig")

    print(f"[TEST INFER] output saved: {output_path}")
    return output


def _extract_trainer_eval_summary(trainer_eval_metrics: Dict[str, float]) -> Dict[str, Optional[float]]:
    return {
        "trainer_eval_rouge1": trainer_eval_metrics.get("trainer_eval_rouge1"),
        "trainer_eval_rouge2": trainer_eval_metrics.get("trainer_eval_rouge2"),
        "trainer_eval_rougeL": trainer_eval_metrics.get("trainer_eval_rougeL"),
        "trainer_eval_final_score": trainer_eval_metrics.get("trainer_eval_final_score"),
        "trainer_eval_final_score_x100": trainer_eval_metrics.get("trainer_eval_final_score_x100"),
        "trainer_eval_loss": trainer_eval_metrics.get("trainer_eval_loss"),
    }


def train_model(config, device) -> Tuple[str, Dict[str, float], Dict[str, object]]:
    set_seed(config["training"]["seed"])

    model, tokenizer = load_tokenizer_and_model_for_train(config, device)
    preprocessor = Preprocess(config["tokenizer"]["bos_token"], config["tokenizer"]["eos_token"])
    train_dataset, val_dataset = prepare_train_dataset(config, preprocessor, tokenizer)

    trainer = load_trainer_for_train(config, model, tokenizer, train_dataset, val_dataset)
    trainer.train()

    trainer_eval_metrics = trainer.evaluate(metric_key_prefix="trainer_eval")
    trainer_eval_summary = _extract_trainer_eval_summary(trainer_eval_metrics)

    output_dir = config["general"]["output_dir"]
    result_dir = config["inference"]["result_path"]
    ensure_dir(output_dir)
    ensure_dir(result_dir)

    best_ckpt = trainer.state.best_model_checkpoint
    final_epoch = trainer.state.epoch
    train_summary = {
        "best_model_checkpoint": best_ckpt,
        "best_metric": trainer.state.best_metric,
        "metric_for_best_model": config["training"].get("metric_for_best_model"),
        "greater_is_better": config["training"].get("greater_is_better"),
        "num_train_epochs_config": config["training"]["num_train_epochs"],
        "final_epoch": final_epoch,
        "global_step": trainer.state.global_step,
    }

    best_model_dir = os.path.join(output_dir, "best_model")
    ensure_dir(best_model_dir)

    if best_ckpt and os.path.isdir(best_ckpt):
        print(f"[TRAIN] best checkpoint from trainer state: {best_ckpt}")
        best_model = BartForConditionalGeneration.from_pretrained(best_ckpt)
        best_model.save_pretrained(best_model_dir)
    else:
        print("[WARN] best_model_checkpoint not found. Saving current trainer.model as fallback")
        trainer.model.save_pretrained(best_model_dir)

    tokenizer.save_pretrained(best_model_dir)
    print(f"[TRAIN] best model directory prepared: {best_model_dir}")

    save_generic_metrics(trainer_eval_metrics, result_dir, prefix="trainer_eval_metrics")
    save_generic_metrics(train_summary, result_dir, prefix="train_summary")

    if bool(config["training"].get("use_wandb", False)):
        import wandb

        wandb.finish()

    return best_model_dir, trainer_eval_summary, train_summary


def compare_eval_metrics(
    result_dir: str,
    trainer_eval_summary: Dict[str, Optional[float]],
    reload_dev_metrics: Dict[str, float],
    model_path: str,
):
    compare = {
        "model_path": model_path,
        **trainer_eval_summary,
        "reload_dev_rouge1": reload_dev_metrics.get("rouge1"),
        "reload_dev_rouge2": reload_dev_metrics.get("rouge2"),
        "reload_dev_rougeL": reload_dev_metrics.get("rougeL"),
        "reload_dev_final_score": reload_dev_metrics.get("final_score"),
        "reload_dev_final_score_x100": reload_dev_metrics.get("final_score_x100"),
    }

    trainer_x100 = trainer_eval_summary.get("trainer_eval_final_score_x100")
    reload_x100 = reload_dev_metrics.get("final_score_x100")
    if trainer_x100 is not None and reload_x100 is not None:
        compare["abs_gap_final_score_x100"] = abs(float(trainer_x100) - float(reload_x100))

    save_generic_metrics(compare, result_dir, prefix="eval_compare")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./config.yaml")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "train", "dev", "test"])
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    result_dir = config["inference"]["result_path"]
    ensure_dir(result_dir)

    if args.mode in ("all", "train"):
        best_model_dir, trainer_eval_summary, train_summary = train_model(config, device)
        print(f"[MODEL PATH] trainer state best checkpoint: {train_summary.get('best_model_checkpoint')}")
        print(f"[MODEL PATH] reload from: {best_model_dir}")

        reload_model, reload_tokenizer = load_tokenizer_and_model_for_eval(config, device, best_model_dir)

        if args.mode == "all":
            reload_dev_metrics = run_dev_evaluation(
                config=config,
                model=reload_model,
                tokenizer=reload_tokenizer,
                device=device,
                source_tag=f"best_model_reload::{best_model_dir}",
                prefix="reload_dev",
            )
            compare_eval_metrics(result_dir, trainer_eval_summary, reload_dev_metrics, best_model_dir)
            run_test_inference(
                config,
                reload_model,
                reload_tokenizer,
                device,
                source_tag=f"best_model_reload::{best_model_dir}",
            )
            save_generic_metrics(
                {"submission_model_path": best_model_dir, "source_tag": "best_model_reload"},
                result_dir,
                prefix="submission_source",
            )
        return

    load_path = resolve_eval_model_path(config)
    print(f"[MODEL PATH] eval/infer load from: {load_path}")
    model, tokenizer = load_tokenizer_and_model_for_eval(config, device, load_path)

    if args.mode == "dev":
        run_dev_evaluation(
            config=config,
            model=model,
            tokenizer=tokenizer,
            device=device,
            source_tag="direct_eval",
            prefix="dev",
        )

    if args.mode == "test":
        run_test_inference(config, model, tokenizer, device, source_tag="direct_test")
        save_generic_metrics(
            {"submission_model_path": load_path, "source_tag": "direct_test"},
            result_dir,
            prefix="submission_source",
        )


if __name__ == "__main__":
    main()
