# PEFT-Sec: Data Handover (v2)

Parameter-efficient vulnerability detection and root-cause analysis with a QLoRA-fine-tuned Qwen2.5-Coder-1.5B-Instruct.
This document explains what the data team did, what each file contains, and how to use it for training and evaluation.

**Use only the v2 files listed in section 2. Do not mix them with the older files in the same Drive folder (section 6).**
Smthg

---

## 1. What was done to the data

1. **Sources:** Big-Vul, DiverseVul and CVEfixes were cleaned and merged into one schema (C, C++, Python), then deduplicated.
2. **Split:** chronological train / val / test, with no commit shared across splits.
3. **AST sanitization (`ast_pipeline.py`, Tree-sitter):**
   - comments removed
   - local identifiers replaced with `VAR_0, VAR_1, ...`
   - security-relevant names are kept: API/sink calls, module names, **keyword arguments** such as `shell=True` and `verify=False`
   - an AST summary line is added (`[AST] lang=... | nloc=... | sinks=strcpy@L3`)
   - a map from sanitized lines to original lines is kept
4. **Label cleaning (`build_data_v2.py`):**
   - **CWE families:** CWE ids are grouped into 14 families plus `CWE-OTHER` and `CWE-UNKNOWN`. Each family is represented by one id (for example every memory-bounds CWE becomes `CWE-119`).
   - **Root cause:** the CVE description is used only when the commit changes a single function or the text names that function. Otherwise a short family-based explanation is used. Detected sink calls are appended.
   - **Severity:** the real CVSS-based level where known, otherwise the most common level for that CWE family. Each record says which one it is (`severity_source`).
   - **Line labels:** taken from the lines deleted in the fix commit. Not every vulnerable sample has them (`has_vuln_lines`).
5. **Deduplication on the sanitized code**, inside each split and across splits. Samples whose duplicates have conflicting labels were dropped. Test and unit-test functions in the code were removed.
6. **Length filter:** samples are dropped (never truncated) if the prompt is over **900 tokens** or prompt + answer is over **1024 tokens**.
7. **Training selection:** about 1 vulnerable to 2 benign, half of the benign samples taken from the same commits as vulnerable ones (patched "twin" functions as hard negatives). All Python samples are kept and repeated 3 times.

---

## 2. Files to use

| File                                       | What it is                                                | Use it for                                     |
| ------------------------------------------ | --------------------------------------------------------- | ---------------------------------------------- |
| `qlora_train_v2.jsonl`                     | Training set, 21,357 rows (35.1% vulnerable)              | Fine-tuning                                    |
| `qlora_val_v2.jsonl`                       | Balanced validation set, about 600 rows                   | Eval loss during training only                 |
| `val_realistic_v2.parquet`                 | 3,000 validation rows at a natural rate (6.7% vulnerable) | Choosing the decision threshold after training |
| `test_full_ast_v2.parquet`                 | Cleaned test pool, 16,117 rows (11.6% vulnerable)         | Source for the final benchmark (section 5)     |
| `data_report_v2.json`                      | Counts and diagnostics for every step                     | Reference                                      |
| `audit_train_50.csv`, `audit_test_100.csv` | Random samples for manual label checks                    | Label-quality numbers for the report           |

Code (in `src/`): `ast_pipeline.py`, `build_qlora_dataset.py`, `build_data_v2.py`, `agent_orchestrator.py`, `train_unified_qlora.py`, `eval_llm_benchmark.py`, `benchmark_runner.py`.

### Training file format (`.jsonl`, one JSON object per line)

```
sample_id, source, language (AST language), orig_language (C / C++ / Python as labeled in the source data),
is_vuln, has_vuln_lines, cwe_family, severity_source, project, commit_id,
messages: [system, user, assistant]
```

- **user message:** the AST summary line, then the line-numbered sanitized code in a code block.
- **assistant message (the target):** JSON with `is_vulnerable`, `cwe_id`, `severity`, `vulnerable_lines`, `root_cause`.
- The system prompt must stay exactly the same in training and inference. It is `SYSTEM_PROMPT` in `build_qlora_dataset.py`.

### Parquet files (`val_realistic_v2`, `test_full_ast_v2`)

Main columns: `sample_id, source, code, sanitized_code, ast_summary, language, effective_language, is_vuln, cwe_id, cwe_family, severity, cve_description, diff_info, project, commit_id, date, nloc_sanitized, symbol_map_json, line_map_json, n_prompt_tokens`.
`test_full_ast_v2` also has `project_seen_in_train`, `gt_severity`, `gt_severity_source`.

---

## 3. Dataset sizes

|                | Rows   | Vulnerable    | C vuln | C++ vuln | Python vuln        |
| -------------- | ------ | ------------- | ------ | -------- | ------------------ |
| Train (v2)     | 21,357 | 7,492 (35.1%) | 5,586  | 667      | 1,239 (413 unique) |
| Val, realistic | 3,000  | 202 (6.7%)    | 85     | 60       | 57                 |
| Test pool      | 16,117 | 1,865 (11.6%) | 736    | 304      | 825                |

Python benign training samples: 453 unique, also repeated 3 times.

Train label quality (vulnerable rows): unknown CWE 10.7%, line labels available 55.1%, severity from real CVSS 61.1%.

---

## 4. Training settings the data was built for

- Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`, 4-bit NF4 QLoRA (rank 16, alpha 32).
- `max_length 1024`. All rows already fit, so nothing should be truncated.
- Use `qlora_val_v2.jsonl` for eval loss. Make sure the validation limit is at least the file length (about 600 lines).
- Do not tune anything on the test pool.
- Training speed was about 11 hours for 2 epochs on a T4 in the earlier smoke test. Use `--resume` across Colab sessions.
- After training, pick the decision threshold on `val_realistic_v2.parquet`. The training set is 35% vulnerable but real data is about 7-12%, so an untuned model will flag too much.

---

## 5. Evaluation notes (important)

1. **Build the final benchmark from `test_full_ast_v2.parquet`.** The old `test_benchmark_2k.parquet` and the old Cppcheck/Bandit results come from a different test pool. Do not use them.
   - Suggested size: 4,000 rows (a 2,000-row sample has only about 38 C++ vulnerable functions).
   - Change `benchmark_runner.py` to read `test_full_ast_v2.parquet` and write a new benchmark file, then rerun the static baseline.
2. **Group results by `language`, not `effective_language`.** Many C functions fall back to the C++ parser, so `effective_language == "C++"` is mostly C code. Use `effective_language` only to choose the parser or file extension.
3. **Score CWE against `cwe_family`**, and skip rows where it is `CWE-UNKNOWN`. Predicting an exact CWE id is not realistic with this label quality.
4. **Score severity only where `gt_severity_source == "cvss"`.** The other values are family defaults.
5. **Score line localization only on samples that have line labels**, and report line precision as well as recall.
6. Report Python separately. It has little training data (413 unique vulnerable functions) and a much higher vulnerable rate in the test pool (37%) than C (6%).
7. Report results separately for seen and unseen projects (`project_seen_in_train`). About 30% of the test pool comes from projects not in training.
8. Empty `vulnerable_lines` are common in training (45% of vulnerable samples). If the model says "vulnerable" with no lines, fall back to the sink lines in the AST summary.
9. `CWE-OTHER` is a valid training label. Make sure the CWE normalizer in `agent_orchestrator.py` accepts it, otherwise it becomes `CWE-UNKNOWN`.

---

## 6. Older files in the folder (do not use)

`qlora_train_curated_20k.jsonl`, `qlora_train_full.jsonl`, `qlora_val_2k.jsonl`, `test_full_ast.parquet`, `test_full.parquet`, `train_full.parquet`, `train_qlora_balanced*.parquet`, `val_full*.parquet`, and the `03_cleaned` / `04_merged` folders. They are earlier versions or intermediate steps and use different labels or filters.

---

## 7. Known limitations (for the report)

- **Label noise:** Big-Vul and DiverseVul labels are commit-level, so some "vulnerable" functions are not the vulnerable one. About half of the root causes are family templates, not function-specific explanations. See the audit CSVs for measured error rates.
- **Line labels** exist for 55% of vulnerable samples and only cover deleted lines, so fixes that only add code (a missing check) have no line labels.
- **Python is thin:** 413 unique vulnerable functions in training, repeated 3 times.
- **Undated rows:** 43% of training rows have no date. Val and test contain dated rows only, so some training rows may be newer than the test data.
- **Length filter:** functions above 900 prompt tokens were removed (about 20% of test rows, 23% of training rows), so results apply to short and medium functions only.
- **Severity** is largely not recoverable from code. Derived values are mostly `MEDIUM`.
- `CWE-704` has only 31 training samples, too few to learn.
- **C and C++** both come from open-source projects, and the same projects appear in train and test (70% of test rows are from seen projects).

---

## 8. Reproducing the data

```
python ast_pipeline step (notebook cell: runs ASTPreprocessor on train_qlora_balanced / val_full / test_full -> *_ast.parquet)
python build_data_v2.py --python_oversample 3
```

Settings and counts for the exact run are stored in `data_report_v2.json`.
