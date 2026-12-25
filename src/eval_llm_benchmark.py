import argparse
import json
import os
import sys
import time
from typing import Dict, List

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_DIR = "/content/drive/MyDrive/PEFT-Sec"
sys.path.append(f"{BASE_DIR}/src")

from agent_orchestrator import SYSTEM_PROMPT, VulnPrediction, extract_json_candidate, number_lines
from build_qlora_dataset import extract_vulnerable_lines

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def compute_tier_metrics(df: pd.DataFrame) -> Dict:
    y_true = df["is_vuln"].astype(int).tolist()
    y_pred = df["llm_pred"].astype(int).tolist()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tp = sum(1 for t, pr in zip(y_true, y_pred) if t == 1 and pr == 1)
    fp = sum(1 for t, pr in zip(y_true, y_pred) if t == 0 and pr == 1)
    fn = sum(1 for t, pr in zip(y_true, y_pred) if t == 1 and pr == 0)
    tn = sum(1 for t, pr in zip(y_true, y_pred) if t == 0 and pr == 0)
    n = len(df)

    # CWE Top-1 accuracy on true positives with known ground-truth CWE
    tp_known_cwe = df[(df["is_vuln"] == 1) & (df["llm_pred"] == 1) & (df["cwe_id"] != "CWE-UNKNOWN")]
    cwe_acc = (
        float((tp_known_cwe["llm_cwe"] == tp_known_cwe["cwe_id"]).mean())
        if len(tp_known_cwe) > 0
        else 0.0
    )

    # Line localization hit rates on true positives with ground-truth diff lines
    tp_with_gt_lines = df[(df["is_vuln"] == 1) & (df["llm_pred"] == 1) & (df["gt_line_count"] > 0)]
    exact_hits, tol2_hits = 0, 0
    for _, row in tp_with_gt_lines.iterrows():
        gt = set(json.loads(row["gt_vuln_lines_json"]))
        pr = set(json.loads(row["llm_lines_json"]))
        if gt & pr:
            exact_hits += 1
        if any(abs(a - b) <= 2 for a in gt for b in pr):
            tol2_hits += 1

    return {
        "n_samples": int(n),
        "n_vuln": int(sum(y_true)),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "fpr": round(fp / max(1, fp + tn), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "json_valid_rate": round(float(df["llm_json_valid"].mean()), 4) if n else 0.0,
        "strict_raw_json_rate": round(float(df["llm_strict_raw"].mean()), 4) if n else 0.0,
        "cwe_top1_on_tp": round(cwe_acc, 4),
        "cwe_eval_n": int(len(tp_known_cwe)),
        "line_exact_hit_on_tp": round(exact_hits / max(1, len(tp_with_gt_lines)), 4),
        "line_tol2_hit_on_tp": round(tol2_hits / max(1, len(tp_with_gt_lines)), 4),
        "line_eval_n": int(len(tp_with_gt_lines)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_parquet", default=f"{BASE_DIR}/05_splits/test_benchmark_2k.parquet")
    parser.add_argument("--adapter_dir", default="", help="Path to PEFT LoRA adapter dir")
    parser.add_argument("--base_only", action="store_true", help="Evaluate untuned base model")
    parser.add_argument("--tag", default="base_zeroshot", help="Output filename prefix")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_input_tokens", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=180)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick smoke test")
    args = parser.parse_args()

    if not args.base_only and not args.adapter_dir:
        raise ValueError("Pass either --base_only or --adapter_dir <path>.")

    t0 = time.time()
    df = pd.read_parquet(args.test_parquet)
    if args.limit > 0:
        df = df.iloc[: args.limit].copy()
    df = df.reset_index(drop=True)

    # Extract ground-truth sanitized vulnerable lines for localization scoring
    gt_lines_list = []
    for _, row in df.iterrows():
        if int(row["is_vuln"]) == 1:
            lns = extract_vulnerable_lines(
                str(row["source"]),
                str(row["code"]),
                str(row["diff_info"]),
                str(row["line_map_json"]),
            )
        else:
            lns = []
        gt_lines_list.append(lns)
    df["gt_vuln_lines_json"] = [json.dumps(x) for x in gt_lines_list]
    df["gt_line_count"] = [len(x) for x in gt_lines_list]

    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"Device: {torch.cuda.get_device_name(0)} | dtype={compute_dtype} | tag={args.tag}")

    tok_src = MODEL_ID if args.base_only else args.adapter_dir
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for batched causal generation

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if not args.base_only:
        print(f"Loading LoRA adapter from {args.adapter_dir}")
        model = PeftModel.from_pretrained(model, args.adapter_dir)

    model.eval()
    model.config.use_cache = True
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # Build prompts and sort by length to minimize padding overhead
    prompts = []
    for _, row in df.iterrows():
        user_prompt = (
            f"{row['ast_summary']}\n"
            f"```{row['effective_language']}\n"
            f"{number_lines(str(row['sanitized_code']))}\n"
            f"```"
        )
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    raw_outputs = [""] * len(prompts)

    for start in tqdm(range(0, len(order), args.batch_size), desc=f"Eval [{args.tag}]"):
        batch_idx = order[start : start + args.batch_size]
        batch_prompts = [prompts[i] for i in batch_idx]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_tokens,
        ).to(model.device)

        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        decoded = tokenizer.batch_decode(gen_ids[:, input_len:], skip_special_tokens=True)
        for idx, txt in zip(batch_idx, decoded):
            raw_outputs[idx] = txt.strip()

    preds, cwes, sevs, lines_json, causes, valid_flags, strict_flags = [], [], [], [], [], [], []
    for i, raw in enumerate(raw_outputs):
        max_line = max(1, int(df.at[i, "nloc_sanitized"]))
        jstr, is_strict = extract_json_candidate(raw)
        try:
            parsed = VulnPrediction.model_validate_json(jstr)
            clamped = sorted({ln for ln in parsed.vulnerable_lines if 1 <= ln <= max_line})
            preds.append(1 if parsed.is_vulnerable else 0)
            cwes.append(parsed.cwe_id if parsed.is_vulnerable else "NONE")
            sevs.append(parsed.severity if parsed.is_vulnerable else "NONE")
            lines_json.append(json.dumps(clamped if parsed.is_vulnerable else []))
            causes.append(parsed.root_cause)
            valid_flags.append(1)
            strict_flags.append(1 if is_strict else 0)
        except Exception:
            preds.append(0)
            cwes.append("PARSE_FAIL")
            sevs.append("NONE")
            lines_json.append("[]")
            causes.append("")
            valid_flags.append(0)
            strict_flags.append(0)

    df["llm_raw_output"] = raw_outputs
    df["llm_pred"] = preds
    df["llm_cwe"] = cwes
    df["llm_severity"] = sevs
    df["llm_lines_json"] = lines_json
    df["llm_root_cause"] = causes
    df["llm_json_valid"] = valid_flags
    df["llm_strict_raw"] = strict_flags

    report_dir = f"{BASE_DIR}/06_reports"
    os.makedirs(report_dir, exist_ok=True)
    preds_path = f"{report_dir}/{args.tag}_preds.parquet"
    metrics_path = f"{report_dir}/{args.tag}_metrics.json"
    df.to_parquet(preds_path, index=False, compression="snappy")

    metrics = {
        "tag": args.tag,
        "model_id": MODEL_ID,
        "adapter_dir": "NONE (zero-shot)" if args.base_only else args.adapter_dir,
        "benchmark_file": os.path.basename(args.test_parquet),
        "elapsed_sec": round(time.time() - t0, 1),
        "avg_ms_per_sample": round((time.time() - t0) * 1000 / max(1, len(df)), 1),
        "tiers": {
            "overall": compute_tier_metrics(df),
            "C": compute_tier_metrics(df[df["effective_language"] == "C"]),
            "C++": compute_tier_metrics(df[df["effective_language"] == "C++"]),
            "Python": compute_tier_metrics(df[df["effective_language"] == "Python"]),
        },
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved predictions -> {preds_path}")
    print(f"Saved metrics     -> {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
