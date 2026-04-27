import argparse
import os
import time

import pandas as pd
import yaml
from openai import OpenAI
from tqdm import tqdm

from utils import evaluate_summaries, save_metrics, save_preview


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
    config["solar"]["result_path"] = _resolve(config["solar"]["result_path"])
    return config


def build_client(config):
    solar_cfg = config["solar"]
    api_key = solar_cfg.get("api_key") or os.getenv(solar_cfg.get("api_key_env", "UPSTAGE_API_KEY"))
    if not api_key:
        raise ValueError(
            "Solar API key is missing. Set config['solar']['api_key'] or environment variable UPSTAGE_API_KEY."
        )
    return OpenAI(api_key=api_key, base_url=solar_cfg["base_url"])


def build_prompt(dialogue: str):
    system_prompt = "You are an expert in the field of dialogue summarization. Please summarize the following dialogue."
    user_prompt = f"Dialogue:\n{dialogue}\n\nSummary:\n"
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def summarization(client, config, dialogue: str) -> str:
    solar_cfg = config["solar"]
    response = client.chat.completions.create(
        model=solar_cfg["model"],
        messages=build_prompt(dialogue),
        temperature=solar_cfg.get("temperature", 0.2),
        top_p=solar_cfg.get("top_p", 0.3),
    )
    return response.choices[0].message.content


def run_dev_eval(config):
    client = build_client(config)
    dev_path = os.path.join(config["general"]["data_path"], "dev.csv")
    dev_df = pd.read_csv(dev_path)

    max_samples = config["solar"].get("dev_max_samples")
    if max_samples:
        dev_df = dev_df.head(int(max_samples))

    preds = []
    for _, row in tqdm(dev_df.iterrows(), total=len(dev_df)):
        preds.append(summarization(client, config, row["dialogue"]))
        sleep_sec = float(config["solar"].get("sleep_per_request", 0.0))
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    labels = dev_df["summary"].astype(str).tolist()
    metrics = evaluate_summaries(preds, labels, config["inference"]["remove_tokens"])

    out_dir = config["solar"]["result_path"]
    save_metrics(metrics, out_dir, prefix="solar_dev")
    save_preview(preds, labels, out_dir, fnames=dev_df["fname"].tolist(), num_samples=5, prefix="solar_dev")

    pred_df = pd.DataFrame({"fname": dev_df["fname"], "pred": preds, "label": labels})
    pred_df.to_csv(os.path.join(out_dir, "solar_dev_predictions.csv"), index=False, encoding="utf-8-sig")
    print("Solar dev metrics:", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dev_eval(config)


if __name__ == "__main__":
    main()
