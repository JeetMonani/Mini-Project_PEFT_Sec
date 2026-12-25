import argparse
import inspect
import json
import os
import re
from typing import Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
BASE_DIR = "/content/drive/MyDrive/PEFT-Sec"


def load_jsonl_as_tokenized_dataset(
    path: str,
    tokenizer,
    max_length: int = 1536,
    limit: int = 0,
) -> Dataset:
    records = []
    truncated_prompts = 0

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            obj = json.loads(line)
            msgs = obj["messages"]

            prompt_text = tokenizer.apply_chat_template(
                msgs[:2], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            ).rstrip("\n")

            if not full_text.startswith(prompt_text):
                continue

            resp_text = full_text[len(prompt_text) :]
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            resp_ids = tokenizer(resp_text, add_special_tokens=False)["input_ids"]

            # Ensure EOS token terminates the assistant JSON response
            if not resp_ids or resp_ids[-1] != tokenizer.eos_token_id:
                resp_ids = resp_ids + [tokenizer.eos_token_id]

            # Preserve full JSON target even if a long function needs prompt trimming
            max_prompt = max_length - len(resp_ids)
            if max_prompt < 64:
                continue
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[:max_prompt]
                truncated_prompts += 1

            input_ids = prompt_ids + resp_ids
            labels = ([-100] * len(prompt_ids)) + resp_ids
            records.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )

    print(
        f"Loaded {len(records)} examples from {os.path.basename(path)} "
        f"(prompt-truncated: {truncated_prompts})"
    )
    return Dataset.from_list(records)


class AssistantOnlyCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def find_latest_checkpoint(output_dir: str):
    if not os.path.isdir(output_dir):
        return None
    ckpts = []
    for name in os.listdir(output_dir):
        m = re.match(r"^checkpoint-(\d+)$", name)
        if m:
            ckpts.append((int(m.group(1)), os.path.join(output_dir, name)))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def run_sanity_generation(model, tokenizer, val_path: str):
    model.eval()
    model.config.use_cache = True
    print("\n=== Post-Run JSON Generation Sanity Check (2 val samples) ===")

    samples = []
    seen_labels = set()
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj["is_vuln"] not in seen_labels:
                samples.append(obj)
                seen_labels.add(obj["is_vuln"])
            if len(samples) == 2:
                break

    for obj in samples:
        prompt = tokenizer.apply_chat_template(
            obj["messages"][:2], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1280).to(
            model.device
        )
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        try:
            json.loads(gen)
            valid_json = True
        except Exception:
            valid_json = False

        print(f"\n[lang={obj['language']} | ground_truth is_vuln={obj['is_vuln']} | valid_json={valid_json}]")
        print("TARGET:", obj["messages"][2]["content"])
        print("PRED  :", gen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_file",
        default=f"{BASE_DIR}/05_splits/qlora_train_curated_20k.jsonl",
    )
    parser.add_argument(
        "--val_file",
        default=f"{BASE_DIR}/05_splits/qlora_val_2k.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default=f"{BASE_DIR}/07_checkpoints/qwen25_coder_1.5b_qlora_v1",
    )
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.output_dir = f"{BASE_DIR}/07_checkpoints/smoke_test_v1"

    os.makedirs(args.output_dir, exist_ok=True)

    # Detect GPU precision support (T4 = fp16, L4/A100 = bf16)
    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    use_bf16 = major >= 8  # native bf16 only on Ampere+; forces fast fp16 on T4
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)} | compute_dtype={compute_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_limit = 800 if args.smoke_test else 0
    val_limit = 200 if args.smoke_test else 600  # 600 stratified val samples keep eval fast
    train_ds = load_jsonl_as_tokenized_dataset(
        args.train_file, tokenizer, max_length=args.max_length, limit=train_limit
    )
    val_ds = load_jsonl_as_tokenized_dataset(
        args.val_file, tokenizer, max_length=args.max_length, limit=val_limit
    )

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
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Handle eval_strategy vs evaluation_strategy across transformers versions
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"

    ta_kwargs = {
        "output_dir": args.output_dir,
        "num_train_epochs": 1.0 if args.smoke_test else args.epochs,
        "max_steps": 50 if args.smoke_test else -1,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 3 if args.smoke_test else max(10, int(0.05 * (len(train_ds) / (args.batch_size * args.grad_accum)) * args.epochs)),
        "weight_decay": 0.01,
        "max_grad_norm": 0.3,
        "optim": "paged_adamw_8bit",
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": 10 if args.smoke_test else 25,
        eval_key: "steps",
        "eval_steps": 25 if args.smoke_test else args.eval_steps,
        "save_strategy": "steps",
        "save_steps": 50 if args.smoke_test else args.save_steps,
        "save_total_limit": 3,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "group_by_length": True,
        "dataloader_num_workers": 2,
        "prediction_loss_only": True,
        "report_to": "none",
        "seed": 42,
    }

    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_sig}
    training_args = TrainingArguments(**ta_kwargs)
    collator = AssistantOnlyCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    resume_ckpt = find_latest_checkpoint(args.output_dir) if args.resume else None
    if resume_ckpt:
        print(f"Resuming from checkpoint: {resume_ckpt}")

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_adapter_dir = os.path.join(args.output_dir, "final_adapter")
    model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)

    metrics = dict(train_result.metrics)
    metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    with open(os.path.join(args.output_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved LoRA adapter to {final_adapter_dir}")
    print("Metrics:", json.dumps(metrics, indent=2))

    run_sanity_generation(model, tokenizer, args.val_file)


if __name__ == "__main__":
    main()
