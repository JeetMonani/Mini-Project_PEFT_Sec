#!/usr/bin/env python3
"""
build_data_v2.py  -  PEFT-Sec data preparation, steps 2-5.

Run AFTER you have fixed ast_pipeline.py and regenerated
train_qlora_balanced_ast / val_full_ast / test_full_ast (step 1).

Step 2  label cleaning   : CWE families, honest root causes, severity handling,
                           line-label flag (not used for selection), audit files
Step 3  deduplication    : on SANITIZED code, within and across splits, commit leakage
Step 4  split fixes      : undated handling, realistic validation set, seen-project flag
Step 5  training set     : token-length filter (no truncation), Python rebalance,
                           ratio + hard negatives, JSONL output

Outputs (in 05_splits/ and 06_reports/):
  qlora_train_v2.jsonl        training data
  qlora_val_v2.jsonl          balanced eval-loss set (first N lines are balanced)
  val_realistic_v2.parquet    natural-rate validation set for threshold tuning
  test_full_ast_v2.parquet    cleaned test pool (point benchmark_runner.py at this)
  data_report_v2.json         counts and diagnostics
  audit_train_50.csv, audit_test_100.csv   fill in by hand (step 2, item 8)
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_qlora_dataset import (  # noqa: E402  (your existing module)
    SYSTEM_PROMPT,
    extract_vulnerable_lines,
    is_test_function,
    number_lines,
    sanitize_explanation_text,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SEVERITIES = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}

# ----------------------------------------------------------------------------
# Step 2: CWE families.  Representative id -> (members, name, explanation)
# The representative id keeps the output valid for VulnPrediction (CWE-<digits>).
# ----------------------------------------------------------------------------
FAMILIES = {
    "CWE-119": ([119, 120, 121, 122, 125, 126, 129, 131, 787, 805],
                "Memory Bounds Errors",
                "Memory is read or written outside the bounds of a buffer or array because a size or index is not validated."),
    "CWE-190": ([189, 190, 191, 194, 195, 369, 682],
                "Numeric Errors",
                "An arithmetic operation on a size, count or index can overflow, wrap around or divide by zero."),
    "CWE-416": ([415, 416, 672, 763, 825],
                "Use After Free / Double Free",
                "A resource is used after it was freed or is freed more than once."),
    "CWE-476": ([476],
                "NULL Pointer Dereference",
                "A pointer that may be NULL is dereferenced without a check."),
    "CWE-20": ([20, 1284],
               "Improper Input Validation",
               "Externally supplied input is used without sufficient validation."),
    "CWE-200": ([200, 201, 209, 319, 538],
                "Information Exposure",
                "Sensitive information can be exposed to a party that should not see it."),
    "CWE-399": ([399, 400, 401, 404, 617, 674, 770, 772, 834, 835],
                "Resource Management Errors",
                "Resources are consumed or released improperly, allowing leaks, exhaustion or unbounded work."),
    "CWE-362": ([362, 366, 367],
                "Race Condition",
                "Shared state is accessed concurrently without proper synchronization."),
    "CWE-264": ([264, 269, 276, 284, 285, 287, 306, 732, 862, 863],
                "Access Control Errors",
                "A permission, authentication or authorization check is missing or incorrect."),
    "CWE-22": ([22, 23, 59],
               "Path Traversal",
               "A file path built from external input is not restricted to the intended location."),
    "CWE-74": ([74, 77, 78, 79, 89, 94, 917],
               "Injection",
               "Untrusted input is placed into a command, query, script or markup without neutralization."),
    "CWE-502": ([352, 434, 502, 601, 611, 918],
                "Unsafe Parsing / Request Handling",
                "Untrusted data is deserialized, parsed or fetched in an unsafe way."),
    "CWE-310": ([295, 310, 326, 327, 330, 347, 522, 798],
                "Cryptography and Credentials",
                "Cryptographic operations or credentials are handled weakly or incorrectly."),
    "CWE-704": ([457, 665, 704, 843, 908],
                "Type / Initialization Errors",
                "A value is converted, cast or initialized incorrectly before use."),
}
CWE_TO_FAMILY = {m: rep for rep, (members, _, _) in FAMILIES.items() for m in members}
GENERIC_EXPLANATION = "A security-relevant flaw exists in the control or data flow of this function."

FUNC_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "catch", "defined", "else", "do"}


def cwe_family(cwe_id) -> str:
    s = str(cwe_id).strip()
    if s in ("NONE", "", "nan", "None"):
        return "NONE"
    m = re.fullmatch(r"CWE-(\d+)", s)
    if not m:
        return "CWE-UNKNOWN"
    return CWE_TO_FAMILY.get(int(m.group(1)), "CWE-OTHER")


def func_name(code: str, lang: str) -> str:
    code = str(code)
    if lang == "Python":
        m = re.search(r"def\s+(\w+)", code)
        return m.group(1) if m else ""
    header = code.split("{", 1)[0]
    for name in re.findall(r"(\w+)\s*\(", header):
        if name not in FUNC_KEYWORDS:
            return name
    return ""


def san_hash(s) -> str:
    norm = re.sub(r"\s+", " ", str(s)).strip()
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


# ----------------------------------------------------------------------------
# Preparation helpers
# ----------------------------------------------------------------------------
def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    df["san_hash"] = df["sanitized_code"].map(san_hash)
    df["cwe_family"] = [cwe_family(c) if int(v) == 1 else "NONE" for c, v in zip(df["cwe_id"], df["is_vuln"])]
    df["has_known_cwe"] = (df["cwe_family"].isin(["CWE-UNKNOWN", "NONE"]) == False).astype(int)  # noqa: E712
    df["known_sev"] = df["severity"].astype(str).str.upper().isin(SEVERITIES).astype(int)
    df["meta_score"] = df["has_known_cwe"] + df["known_sev"] + (df["diff_info"].astype(str).str.len() > 2).astype(int)
    return df


def basic_filter(df: pd.DataFrame, log: dict, name: str) -> pd.DataFrame:
    n0 = len(df)
    is_test = df["code"].map(lambda c: is_test_function(str(c)))
    keep = (~is_test) & (df["nloc_sanitized"] >= 3)
    df = df[keep].reset_index(drop=True)
    log[f"{name}_removed_tests_or_tiny"] = int(n0 - len(df))
    return df


def dedup_within(df: pd.DataFrame, log: dict, name: str) -> pd.DataFrame:
    n0 = len(df)
    nun = df.groupby("san_hash")["is_vuln"].nunique()
    conflict = set(nun[nun > 1].index)
    df = df[~df["san_hash"].isin(conflict)]
    df = df.sort_values("meta_score", ascending=False, kind="stable").drop_duplicates("san_hash").sort_index()
    log[f"{name}_dedup_removed"] = int(n0 - len(df))
    log[f"{name}_conflicting_hashes"] = int(len(conflict))
    return df.reset_index(drop=True)


def token_counts(texts, tok):
    if tok is None:  # rough estimate, only for dry runs without the tokenizer
        return [int(len(t) / 3.0) + 1 for t in texts]
    out = []
    for i in range(0, len(texts), 2000):
        enc = tok(texts[i:i + 2000], add_special_tokens=False)["input_ids"]
        out.extend(len(x) for x in enc)
    return out


def prompt_text(tok, messages):
    if tok is None:
        return "\n".join(m["content"] for m in messages)
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ----------------------------------------------------------------------------
# Step 2: record building
# ----------------------------------------------------------------------------
def build_root_cause(row, fam: str, single_commit: bool) -> str:
    if int(row["is_vuln"]) == 0:
        return "No security vulnerability detected."
    label = FAMILIES[fam][1] if fam in FAMILIES else None
    prefix = f"{fam} ({label}): " if label else ""

    detail = ""
    desc = str(row["cve_description"]).strip()
    if len(desc) >= 20:
        name = func_name(row["code"], str(row["language"]))
        if single_commit or (len(name) >= 4 and name in desc):
            try:
                smap = json.loads(row["symbol_map_json"])
            except Exception:
                smap = {}
            detail = sanitize_explanation_text(desc, smap)
    if not detail:
        detail = FAMILIES[fam][2] if fam in FAMILIES else GENERIC_EXPLANATION

    sinks = [s for s in str(row["sinks_found"]).split(",") if s][:2]
    if sinks:
        detail += f" Relevant calls: {', '.join(sinks)}."
    return f"{prefix}{detail}"


def build_record(row, fam_sev: dict, single_commit: bool) -> dict:
    is_vuln = int(row["is_vuln"]) == 1
    fam = row["cwe_family"]
    vuln_lines = []
    if is_vuln:
        vuln_lines = extract_vulnerable_lines(
            str(row["source"]), str(row["code"]), str(row["diff_info"]), str(row["line_map_json"])
        )
    sev_src = "none"
    sev = "NONE"
    if is_vuln:
        raw = str(row["severity"]).upper()
        if raw in SEVERITIES:
            sev, sev_src = raw, "cvss"
        else:
            sev, sev_src = fam_sev.get(fam, "MEDIUM"), "family_default"

    target = {
        "is_vulnerable": is_vuln,
        "cwe_id": fam if is_vuln else "NONE",
        "severity": sev,
        "vulnerable_lines": vuln_lines,
        "root_cause": build_root_cause(row, fam, single_commit),
    }
    user_prompt = (
        f"{row['ast_summary']}\n```{row['effective_language']}\n"
        f"{number_lines(str(row['sanitized_code']))}\n```"
    )
    return {
        "sample_id": str(row["sample_id"]),
        "source": str(row["source"]),
        "language": str(row["effective_language"]),
        "orig_language": str(row["language"]),
        "is_vuln": int(is_vuln),
        "has_vuln_lines": int(len(vuln_lines) > 0),
        "cwe_family": fam,
        "severity_source": sev_src,
        "project": str(row["project"]),
        "commit_id": str(row["commit_id"]),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def attach_records(df, fam_sev, commit_n, tok, label):
    recs, ptoks, rtoks = [], [], []
    for _, row in df.iterrows():
        cid = str(row["commit_id"])
        single = bool(cid) and commit_n.get(cid, 0) == 1
        recs.append(build_record(row, fam_sev, single))
    prompts = [prompt_text(tok, r["messages"][:2]) for r in recs]
    ptoks = token_counts(prompts, tok)
    rtoks = token_counts([r["messages"][2]["content"] for r in recs], tok)
    df = df.copy()
    df["rec"] = recs
    df["n_prompt_tokens"] = ptoks
    df["n_resp_tokens"] = rtoks
    print(f"[{label}] built {len(df)} records")
    return df


def write_jsonl(recs, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# Step 5: training-set selection
# ----------------------------------------------------------------------------
def select_train(pool: pd.DataFrame, a) -> pd.DataFrame:
    seed = a.seed
    v = pool[pool["is_vuln"] == 1]
    b = pool[pool["is_vuln"] == 0]
    n_vuln = int(a.max_train / (1 + a.benign_ratio))

    py_v = v[v["language"] == "Python"]
    oth_v = v[v["language"] != "Python"]
    need = max(0, n_vuln - len(py_v))
    weights = 1.0 + 2.0 * oth_v["has_known_cwe"].astype(float)  # prefer known CWE; lines are NOT used
    sel_v = pd.concat([py_v, oth_v.sample(n=min(need, len(oth_v)), weights=weights, random_state=seed)])

    vcommits = set(sel_v["commit_id"].astype(str)) - {""}
    parts = [sel_v]
    for lang, cnt in sel_v["language"].value_counts().items():
        bl = b[b["language"] == lang]
        take = min(len(bl), int(cnt * a.benign_ratio))
        hard = bl[bl["commit_id"].astype(str).isin(vcommits)]
        other = bl[~bl["commit_id"].astype(str).isin(vcommits)]
        h = min(len(hard), int(take * a.hard_frac))
        parts.append(hard.sample(n=h, random_state=seed))
        parts.append(other.sample(n=min(len(other), take - h), random_state=seed))
    sel = pd.concat(parts)

    if a.python_oversample > 1:
        py = sel[sel["language"] == "Python"]
        sel = pd.concat([sel] + [py] * (a.python_oversample - 1))
    return sel.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def summarize(df: pd.DataFrame, extra=None) -> dict:
    out = {
        "total": int(len(df)),
        "vuln": int((df["is_vuln"] == 1).sum()),
        "vuln_pct": round(100.0 * float((df["is_vuln"] == 1).mean()), 2) if len(df) else 0.0,
        "by_orig_language": df["language"].value_counts().to_dict(),
        "by_effective_language": df["effective_language"].value_counts().to_dict(),
        "vuln_by_orig_language": df[df["is_vuln"] == 1]["language"].value_counts().to_dict(),
    }
    vv = df[df["is_vuln"] == 1]
    if len(vv):
        out["vuln_cwe_unknown_pct"] = round(100.0 * float((vv["cwe_family"] == "CWE-UNKNOWN").mean()), 2)
        out["vuln_cwe_family_counts"] = vv["cwe_family"].value_counts().to_dict()
    if extra:
        out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/content/drive/MyDrive/PEFT-Sec")
    ap.add_argument("--train_file", default="train_qlora_balanced_ast.parquet")
    ap.add_argument("--val_file", default="val_full_ast.parquet")
    ap.add_argument("--test_file", default="test_full_ast.parquet")
    ap.add_argument("--max_prompt_tokens", type=int, default=900)
    ap.add_argument("--max_length", type=int, default=1024, help="prompt + response limit used in training")
    ap.add_argument("--max_train", type=int, default=20000)
    ap.add_argument("--benign_ratio", type=float, default=2.0, help="benign per vulnerable")
    ap.add_argument("--hard_frac", type=float, default=0.5, help="share of benign from same commits as vulnerable")
    ap.add_argument("--python_oversample", type=int, default=2)
    ap.add_argument("--exclude_undated_train", action="store_true")
    ap.add_argument("--val_train_n", type=int, default=600)
    ap.add_argument("--val_realistic_n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_tokenizer", action="store_true", help="dry run with a rough token estimate")
    a = ap.parse_args()

    split_dir = f"{a.base}/05_splits"
    report_dir = f"{a.base}/06_reports"
    os.makedirs(report_dir, exist_ok=True)
    log = {}

    tok = None
    if not a.no_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_ID)

    # ---- load + prepare -----------------------------------------------------
    train = prep(pd.read_parquet(f"{split_dir}/{a.train_file}"))
    val = prep(pd.read_parquet(f"{split_dir}/{a.val_file}"))
    test = prep(pd.read_parquet(f"{split_dir}/{a.test_file}"))
    log["loaded"] = {"train": len(train), "val": len(val), "test": len(test)}

    # ---- step 4 (item 11): undated rows ----------------------------------------
    log["train_undated_pct"] = round(100.0 * float((train["date"].astype(str) == "").mean()), 2)
    if a.exclude_undated_train:
        train = train[train["date"].astype(str) != ""].reset_index(drop=True)

    train = basic_filter(train, log, "train")
    val = basic_filter(val, log, "val")
    test = basic_filter(test, log, "test")

    # ---- step 3: dedup on SANITIZED code ------------------------------------------
    train = dedup_within(train, log, "train")
    val = dedup_within(val, log, "val")
    test = dedup_within(test, log, "test")

    test_h, val_h = set(test["san_hash"]), set(val["san_hash"])
    n = len(train)
    train = train[~train["san_hash"].isin(test_h | val_h)].reset_index(drop=True)
    log["train_removed_hash_overlap_with_val_test"] = int(n - len(train))
    n = len(val)
    val = val[~val["san_hash"].isin(test_h)].reset_index(drop=True)
    log["val_removed_hash_overlap_with_test"] = int(n - len(val))

    def commits(df):
        return set(df["commit_id"].astype(str)) - {""}

    n = len(train)
    train = train[~train["commit_id"].astype(str).isin(commits(val) | commits(test))].reset_index(drop=True)
    log["train_removed_commit_overlap"] = int(n - len(train))
    n = len(val)
    val = val[~val["commit_id"].astype(str).isin(commits(test))].reset_index(drop=True)
    log["val_removed_commit_overlap"] = int(n - len(val))
    assert not (set(train["san_hash"]) & (val_h | test_h))
    assert not (commits(train) & (commits(val) | commits(test)))
    assert not (commits(val) & commits(test))

    # ---- step 2: labels --------------------------------------------------------------
    allv = pd.concat([train, val, test])
    allv = allv[(allv["is_vuln"] == 1) & (allv["commit_id"].astype(str) != "")]
    commit_n = allv["commit_id"].astype(str).value_counts().to_dict()

    tv = train[(train["is_vuln"] == 1) & (train["known_sev"] == 1)]
    fam_sev = tv.groupby("cwe_family")["severity"].agg(lambda s: s.str.upper().mode().iloc[0]).to_dict()
    log["family_default_severity"] = fam_sev

    train = attach_records(train, fam_sev, commit_n, tok, "train")
    val = attach_records(val, fam_sev, commit_n, tok, "val")
    test = attach_records(test, fam_sev, commit_n, tok, "test")

    # ---- step 5: token-length filter (drop, never truncate) -----------------------------
    n = len(train)
    train = train[(train["n_prompt_tokens"] <= a.max_prompt_tokens)
                  & (train["n_prompt_tokens"] + train["n_resp_tokens"] + 1 <= a.max_length)].reset_index(drop=True)
    log["train_dropped_too_long"] = int(n - len(train))
    n = len(val)
    val = val[val["n_prompt_tokens"] <= a.max_prompt_tokens].reset_index(drop=True)
    log["val_dropped_too_long"] = int(n - len(val))
    n = len(test)
    test = test[test["n_prompt_tokens"] <= a.max_prompt_tokens].reset_index(drop=True)
    log["test_dropped_too_long"] = int(n - len(test))

    # ---- step 5: training selection ---------------------------------------------------------
    train_sel = select_train(train, a)
    write_jsonl(train_sel["rec"].tolist(), f"{split_dir}/qlora_train_v2.jsonl")

    # ---- step 4: validation sets -----------------------------------------------------------------
    half = a.val_train_n // 2
    vv = val[val["is_vuln"] == 1]
    vb = val[val["is_vuln"] == 0]
    val_bal = pd.concat([vv.sample(n=min(half, len(vv)), random_state=a.seed),
                         vb.sample(n=min(half, len(vb)), random_state=a.seed)]).sample(frac=1.0, random_state=a.seed)
    write_jsonl(val_bal["rec"].tolist(), f"{split_dir}/qlora_val_v2.jsonl")

    val_real = val.sample(n=min(a.val_realistic_n, len(val)), random_state=a.seed).reset_index(drop=True)
    val_real_out = val_real.drop(columns=["rec"])
    val_real_out["gt_cwe_family"] = val_real["cwe_family"]
    val_real_out.to_parquet(f"{split_dir}/val_realistic_v2.parquet", index=False, compression="snappy")

    # ---- test pool for the benchmark ----------------------------------------------------------------
    seen = set(train_sel["project"].astype(str))
    test_out = test.drop(columns=["rec"]).copy()
    test_out["project_seen_in_train"] = test_out["project"].astype(str).isin(seen).astype(int)
    test_out["gt_severity"] = [r["messages"][2]["content"] and json.loads(r["messages"][2]["content"])["severity"]
                               for r in test["rec"]]
    test_out["gt_severity_source"] = [r["severity_source"] for r in test["rec"]]
    test_out.to_parquet(f"{split_dir}/test_full_ast_v2.parquet", index=False, compression="snappy")

    # ---- audit files (step 2, item 8) ---------------------------------------------------------------------
    def audit_rows(df, n_rows, stratify):
        if stratify:
            h = n_rows // 2
            d = pd.concat([df[df["is_vuln"] == 1].sample(n=min(h, int((df["is_vuln"] == 1).sum())), random_state=a.seed),
                           df[df["is_vuln"] == 0].sample(n=min(h, int((df["is_vuln"] == 0).sum())), random_state=a.seed)])
        else:
            d = df.sample(n=min(n_rows, len(df)), random_state=a.seed)
        out = pd.DataFrame({
            "sample_id": d["sample_id"], "source": d["source"], "language": d["language"],
            "is_vuln_label": d["is_vuln"], "cwe_family": d["cwe_family"],
            "target_json": [r["messages"][2]["content"] for r in d["rec"]],
            "code_head": d["code"].astype(str).str.slice(0, 1500),
        })
        for col in ("label_correct", "cwe_correct", "root_cause_ok", "notes"):
            out[col] = ""
        return out

    audit_rows(train_sel.drop_duplicates("sample_id"), 50, False).to_csv(f"{report_dir}/audit_train_50.csv", index=False)
    audit_rows(test, 100, True).to_csv(f"{report_dir}/audit_test_100.csv", index=False)

    # ---- report -------------------------------------------------------------------------------------------------
    train_rec_lines = train_sel["rec"].map(lambda r: r["has_vuln_lines"])
    report = {
        "settings": {k: v for k, v in vars(a).items()},
        "steps_log": log,
        "train_selected": summarize(train_sel, {
            "vuln_with_line_labels_pct": round(100.0 * float(train_rec_lines[train_sel["is_vuln"] == 1].mean()), 2),
            "severity_from_cvss_pct": round(100.0 * float(
                (train_sel[train_sel["is_vuln"] == 1]["rec"].map(lambda r: r["severity_source"]) == "cvss").mean()), 2),
        }),
        "val_balanced": summarize(val_bal),
        "val_realistic": summarize(val_real),
        "test_pool": summarize(test_out, {
            "projects_seen_in_train_pct": round(100.0 * float(test_out["project_seen_in_train"].mean()), 2),
        }),
    }
    with open(f"{report_dir}/data_report_v2.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("steps_log", "train_selected", "val_realistic", "test_pool")},
                     indent=2, default=str))
    print("\nNext: point benchmark_runner.py at test_full_ast_v2.parquet, delete test_benchmark_2k.parquet, rerun it.")


if __name__ == "__main__":
    main()
