# PEFT-Sec

Parameter-efficient fine-tuning of a code language model for vulnerability detection.

Given a function in C, C++ or Python, PEFT-Sec returns a JSON report:

```json
{
  "is_vulnerable": true,
  "cwe_id": "CWE-119",
  "severity": "MEDIUM",
  "vulnerable_lines": [],
  "root_cause": "CWE-119 (Memory Bounds Errors): ..."
}
```

## Model

- **Base:** `Qwen/Qwen2.5-Coder-3B-Instruct`
- **Method:** QLoRA (4-bit NF4), LoRA r=16, alpha=32, dropout 0.05
- **Training:** 12,832 samples (50% vulnerable), 1 epoch, 802 steps, 1,024-token limit, loss on the answer only
- **Hardware:** one NVIDIA T4 (Kaggle)
- **Adapter:** `adapter_full.zip` in [Releases](https://github.com/JeetMonani/Mini-Project_PEFT_Sec/releases)

## Data

Derived from Big-Vul, DiverseVul and CVEfixes. Code is parsed with Tree-sitter, comments are removed, local variables are renamed and an `[AST]` summary line is added. The training file `qlora_train_v2.jsonl` has 21,357 rows (19,625 after removing duplicate inputs).

## Results

400 balanced test samples:

| Method | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| PEFT-Sec | 67.8% | 69.2% | 64.0% | 0.665 |
| PEFT-Sec + threshold | 67.0% | 62.4% | 85.5% | 0.722 |
| TF-IDF + logistic regression | 68.0% | 66.4% | 73.0% | 0.695 |
| Cppcheck + Bandit (strict) | 49.5% | 41.7% | 2.5% | 0.047 |
| Cppcheck + Bandit (broad) | 49.5% | 48.1% | 13.0% | 0.205 |

- ROC-AUC: 0.765 (PEFT-Sec), 0.746 (TF-IDF)
- Exact CWE family match on vulnerable samples: 25.5%
- The threshold was chosen on 100 validation samples. The TF-IDF threshold was not tuned.

## Limitations

- The test set is a random split of the training file: 324 of 400 samples share a commit with training data. Performance on unrelated code is likely lower.
- The test set is 50% vulnerable; real code is mostly safe, so precision in practice would be lower.
- Labels come from fix commits and are noisy.
- Root causes are standard text per CWE family, not code-specific explanations.
- Severity and vulnerable lines were not evaluated.
- Only single functions up to about 1,024 tokens were tested.
- The static tools saw isolated, sanitised snippets, which disadvantages them.

## Running the model

1. Open a GPU notebook (for example, Kaggle with a T4).
2. Download `adapter_full.zip` from Releases and add it to the notebook.
3. Load the base model in 4-bit, attach the adapter with `peft.PeftModel.from_pretrained`, and preprocess input with `src/ast_pipeline.py` before prompting.

Note: `src/agent_orchestrator.py` and the `train_unified_qlora.py` / `eval_llm_benchmark.py` scripts are configured for the 1.5B model and were not used for the results above.

## Disclaimer

A research prototype built as a college mini project. It is not a replacement for a security review.
