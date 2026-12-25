import ast
import json
import os
import re
from typing import Dict, List

import pandas as pd

SYSTEM_PROMPT = (
    "You are PEFT-Sec, a code security analyzer. Given an AST summary and "
    "line-numbered sanitized source code, detect whether a security vulnerability "
    "exists and respond ONLY with valid JSON containing keys: "
    "is_vulnerable (bool), cwe_id (string), severity (CRITICAL|HIGH|MEDIUM|LOW|UNKNOWN|NONE), "
    "vulnerable_lines (list of ints), and root_cause (concise 1-2 sentence explanation)."
)

CWE_NAMES: Dict[str, str] = {
    "CWE-20": "Improper Input Validation",
    "CWE-22": "Path Traversal",
    "CWE-74": "Injection",
    "CWE-77": "Command Injection",
    "CWE-78": "OS Command Injection",
    "CWE-79": "Cross-site Scripting (XSS)",
    "CWE-89": "SQL Injection",
    "CWE-94": "Code Injection",
    "CWE-119": "Buffer Operations Outside Memory Bounds",
    "CWE-120": "Classic Buffer Overflow",
    "CWE-121": "Stack-based Buffer Overflow",
    "CWE-122": "Heap-based Buffer Overflow",
    "CWE-125": "Out-of-bounds Read",
    "CWE-129": "Improper Validation of Array Index",
    "CWE-134": "Use of Externally-Controlled Format String",
    "CWE-189": "Numeric Error",
    "CWE-190": "Integer Overflow or Wraparound",
    "CWE-191": "Integer Underflow",
    "CWE-200": "Exposure of Sensitive Information",
    "CWE-252": "Unchecked Return Value",
    "CWE-264": "Permissions, Privileges, and Access Controls",
    "CWE-269": "Improper Privilege Management",
    "CWE-276": "Incorrect Default Permissions",
    "CWE-284": "Improper Access Control",
    "CWE-285": "Improper Authorization",
    "CWE-287": "Improper Authentication",
    "CWE-295": "Improper Certificate Validation",
    "CWE-310": "Cryptographic Issues",
    "CWE-347": "Improper Verification of Cryptographic Signature",
    "CWE-362": "Race Condition",
    "CWE-369": "Divide By Zero",
    "CWE-399": "Resource Management Error",
    "CWE-400": "Uncontrolled Resource Consumption",
    "CWE-401": "Memory Leak",
    "CWE-404": "Improper Resource Shutdown or Release",
    "CWE-415": "Double Free",
    "CWE-416": "Use After Free",
    "CWE-434": "Unrestricted Upload of Dangerous File",
    "CWE-476": "NULL Pointer Dereference",
    "CWE-502": "Deserialization of Untrusted Data",
    "CWE-522": "Insufficiently Protected Credentials",
    "CWE-601": "Open Redirect",
    "CWE-611": "Improper Restriction of XML External Entity (XXE)",
    "CWE-617": "Reachable Assertion",
    "CWE-665": "Improper Initialization",
    "CWE-674": "Uncontrolled Recursion",
    "CWE-682": "Incorrect Calculation",
    "CWE-704": "Incorrect Type Conversion or Cast",
    "CWE-732": "Incorrect Permission Assignment",
    "CWE-754": "Improper Check for Unusual or Exceptional Conditions",
    "CWE-755": "Improper Handling of Exceptional Conditions",
    "CWE-770": "Allocation of Resources Without Limits",
    "CWE-772": "Missing Release of Resource after Effective Lifetime",
    "CWE-787": "Out-of-bounds Write",
    "CWE-798": "Use of Hard-coded Credentials",
    "CWE-835": "Infinite Loop",
    "CWE-862": "Missing Authorization",
    "CWE-863": "Incorrect Authorization",
    "CWE-908": "Use of Uninitialized Resource",
    "CWE-918": "Server-Side Request Forgery (SSRF)",
}

TRAILER_RE = re.compile(
    r"(?im)^(signed-off-by|reviewed-by|acked-by|tested-by|reported-by|cc|co-authored-by|change-id|bug|fixes|cherry picked|git-svn-id|merge|pull request)\s*:.*$"
)
URL_RE = re.compile(r"https?://\S+")
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
HASH_RE = re.compile(r"\b[0-9a-f]{12,40}\b")

TEST_FUNC_RE = re.compile(
    r"(?m)(?:^\s*(?:async\s+)?def\s+test_\w+\s*\(|\bTEST(?:_F|_P)?\s*\(|\b(?:EXPECT|ASSERT)_(?:EQ|NE|TRUE|FALSE|CALL|THAT|THROW|LT|GT|LE|GE)\s*\(|\bclass\s+Test\w+|\bMock[A-Z]\w*\s*\()"
)

VULN_SENTENCE_RE = re.compile(
    r"\b(vulnerab\w*|allow\w*|overflow|underflow|out-of-bounds|oob|bypass\w*|inject\w*|redirect\w*|dereferenc\w*|crash\w*|leak\w*|use-after-free|double[- ]free|race condition|missing|improper\w*|untrusted|arbitrary|execut\w*|attacker\w*|crafted|malicious|flaw|bug|bounds|null pointer|memory|buffer|sanitiz\w*|validat\w*|auth\w*|privileg\w*|permission\w*|traversal|denial of service|dos|exhaust\w*|infinite loop|recursion|corrupt\w*|disclos\w*|expos\w*|uninitialized|escalat\w*|spoof\w*|forgery|unchecked|incorrect\w*|fail\w*\s+to)\b",
    re.IGNORECASE,
)


def is_test_function(code: str) -> bool:
    return bool(TEST_FUNC_RE.search(code))


def number_lines(sanitized_code: str) -> str:
    return "\n".join(
        f"{idx}: {line}" for idx, line in enumerate(sanitized_code.splitlines(), start=1)
    )


def unwrap_cve_description(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if s.startswith("[{") or s.startswith("[{'"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                en_vals = [
                    str(item.get("value", "")).strip()
                    for item in parsed
                    if isinstance(item, dict) and item.get("lang") == "en" and item.get("value")
                ]
                if en_vals:
                    return " ".join(en_vals)
                any_vals = [
                    str(item.get("value", "")).strip()
                    for item in parsed
                    if isinstance(item, dict) and item.get("value")
                ]
                if any_vals:
                    return " ".join(any_vals)
        except Exception:
            m = re.search(r"['\"]value['\"]\s*:\s*['\"](.+?)['\"]\s*[},]", s)
            if m:
                return m.group(1)
    return s


def extract_vulnerable_lines(
    source: str,
    orig_code: str,
    diff_info: str,
    line_map_json: str,
    max_lines: int = 8,
) -> List[int]:
    if not diff_info or len(diff_info.strip()) < 3:
        return []

    candidate_texts: List[str] = []
    if source == "CVEfixes":
        try:
            parsed = ast.literal_eval(diff_info)
            if isinstance(parsed, dict):
                for _, txt in parsed.get("deleted", []):
                    s = str(txt).strip()
                    if len(s) >= 4 and s not in ("{", "}", "};", ");"):
                        candidate_texts.append(s)
        except Exception:
            return []
    elif source == "BigVul":
        for raw_ln in diff_info.splitlines():
            s = raw_ln.strip()
            if len(s) >= 4 and s not in ("{", "}", "};", ");"):
                candidate_texts.append(s)
    else:
        return []

    if not candidate_texts:
        return []

    try:
        san_to_orig = json.loads(line_map_json)
        orig_to_san = {int(orig): int(san) for san, orig in san_to_orig.items()}
    except Exception:
        return []

    orig_lines = [ln.strip() for ln in orig_code.splitlines()]
    cand_set = set(candidate_texts)
    matched_san: List[int] = []

    for orig_idx, stripped_ln in enumerate(orig_lines, start=1):
        if stripped_ln and stripped_ln in cand_set and orig_idx in orig_to_san:
            matched_san.append(orig_to_san[orig_idx])

    return sorted(set(matched_san))[:max_lines]


def sanitize_explanation_text(text: str, symbol_map: Dict[str, str], max_chars: int = 240) -> str:
    if not text:
        return ""
    cleaned = unwrap_cve_description(text)
    cleaned = TRAILER_RE.sub("", cleaned)
    cleaned = URL_RE.sub("", cleaned)
    cleaned = CVE_RE.sub("this vulnerability", cleaned)
    cleaned = HASH_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:;.,\n\t")

    if not cleaned:
        return ""

    # Map original identifiers to VAR_x so explanation aligns with sanitized code
    if symbol_map:
        orig_to_var = {orig: var for var, orig in symbol_map.items() if len(orig) >= 3}
        if orig_to_var:
            pattern = re.compile(
                r"\b(" + "|".join(re.escape(k) for k in sorted(orig_to_var, key=len, reverse=True)) + r")\b"
            )
            cleaned = pattern.sub(lambda m: orig_to_var[m.group(1)], cleaned)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 10]
    if not sentences:
        return ""

    # Skip product-bio intro sentences; pick the first sentence(s) describing the actual flaw
    vuln_sents = [s for s in sentences if VULN_SENTENCE_RE.search(s)]
    chosen = vuln_sents if vuln_sents else sentences

    out = chosen[0]
    if len(chosen) > 1 and len(out) + len(chosen[1]) + 1 <= max_chars:
        out = f"{out} {chosen[1]}"
    if len(out) > max_chars:
        out = out[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    if out and out[-1] not in ".!?":
        out += "."
    return out


def build_root_cause(row, symbol_map: Dict[str, str], vuln_lines: List[int]) -> str:
    if int(row["is_vuln"]) == 0:
        return "No security vulnerability detected."

    cwe_id = str(row["cwe_id"])
    cwe_label = CWE_NAMES.get(cwe_id, "")
    prefix = f"{cwe_id} ({cwe_label}): " if cwe_label else (f"{cwe_id}: " if cwe_id != "CWE-UNKNOWN" else "")

    raw_detail = str(row["cve_description"]).strip()
    if len(raw_detail) < 20:
        raw_detail = str(row["commit_msg"]).strip()

    detail = sanitize_explanation_text(raw_detail, symbol_map)
    if detail:
        return f"{prefix}{detail}"

    sinks = str(row["sinks_found"]).strip()
    if sinks:
        return f"{prefix}Potential unsafe handling around {sinks.split(',')[0]}."
    if vuln_lines:
        return f"{prefix}Vulnerable logic localized near line(s) {vuln_lines}."
    return f"{prefix}Security flaw detected in function control or data flow."


def build_record(row) -> Dict:
    san_code = str(row["sanitized_code"])
    ast_sum = str(row["ast_summary"])
    is_vuln = bool(int(row["is_vuln"]) == 1)

    try:
        symbol_map = json.loads(row["symbol_map_json"])
    except Exception:
        symbol_map = {}

    vuln_lines = (
        extract_vulnerable_lines(
            str(row["source"]),
            str(row["code"]),
            str(row["diff_info"]),
            str(row["line_map_json"]),
        )
        if is_vuln
        else []
    )

    target = {
        "is_vulnerable": is_vuln,
        "cwe_id": str(row["cwe_id"]) if is_vuln else "NONE",
        "severity": str(row["severity"]) if is_vuln else "NONE",
        "vulnerable_lines": vuln_lines,
        "root_cause": build_root_cause(row, symbol_map, vuln_lines),
    }

    user_prompt = (
        f"{ast_sum}\n"
        f"```{row['effective_language']}\n"
        f"{number_lines(san_code)}\n"
        f"```"
    )

    return {
        "sample_id": str(row["sample_id"]),
        "source": str(row["source"]),
        "language": str(row["effective_language"]),
        "is_vuln": int(row["is_vuln"]),
        "has_vuln_lines": int(len(vuln_lines) > 0),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def write_jsonl(records: List[Dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    base = "/content/drive/MyDrive/PEFT-Sec"
    split_dir = f"{base}/05_splits"
    report_dir = f"{base}/06_reports"
    os.makedirs(report_dir, exist_ok=True)

    max_chars = 4500
    min_nloc = 3
    seed = 42

    train_df = pd.read_parquet(f"{split_dir}/train_qlora_balanced_ast.parquet")
    val_df = pd.read_parquet(f"{split_dir}/val_full_ast.parquet")

    # Filter length + remove unit-test functions from both classes
    tr_test_mask = train_df["code"].map(is_test_function)
    va_test_mask = val_df["code"].map(is_test_function)
    print(f"Unit-test functions filtered -> train: {tr_test_mask.sum()} | val: {va_test_mask.sum()}")

    train_filt = train_df[
        (~tr_test_mask)
        & (train_df["nloc_sanitized"] >= min_nloc)
        & (train_df["sanitized_code"].str.len() <= max_chars)
    ].reset_index(drop=True)

    val_filt = val_df[
        (~va_test_mask)
        & (val_df["nloc_sanitized"] >= min_nloc)
        & (val_df["sanitized_code"].str.len() <= max_chars)
    ].reset_index(drop=True)

    print(f"Train kept: {len(train_filt)}/{len(train_df)} | Val kept: {len(val_filt)}/{len(val_df)}")

    train_records = [build_record(row) for _, row in train_filt.iterrows()]
    write_jsonl(train_records, f"{split_dir}/qlora_train_full.jsonl")

    # Curated 20k high-signal slice
    train_filt["has_lines"] = [r["has_vuln_lines"] for r in train_records]
    train_filt["_rec_idx"] = range(len(train_records))
    train_filt["quality_score"] = (
        (train_filt["cwe_id"] != "CWE-UNKNOWN").astype(int) * 2
        + (train_filt["severity"] != "UNKNOWN").astype(int) * 2
        + train_filt["has_lines"].astype(int) * 3
        + (train_filt["effective_language"] == "Python").astype(int) * 3
    )

    vuln_pool = train_filt[train_filt["is_vuln"] == 1].sort_values(by=["quality_score"], ascending=False)
    sel_vuln = vuln_pool.head(min(10000, len(vuln_pool)))

    benign_pool = train_filt[train_filt["is_vuln"] == 0]
    sel_benign_parts = []
    for lang, v_cnt in sel_vuln["effective_language"].value_counts().items():
        b_lang = benign_pool[benign_pool["effective_language"] == lang]
        take = min(len(b_lang), int(v_cnt * 1.15)) if lang == "Python" else min(len(b_lang), int(v_cnt))
        sel_benign_parts.append(b_lang.sample(n=take, random_state=seed))

    sel_curated = (
        pd.concat([sel_vuln] + sel_benign_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
    )
    curated_records = [train_records[i] for i in sel_curated["_rec_idx"].tolist()]
    write_jsonl(curated_records, f"{split_dir}/qlora_train_curated_20k.jsonl")

    # Stratified validation slice (2,000 samples)
    val_v = val_filt[val_filt["is_vuln"] == 1]
    val_b = val_filt[val_filt["is_vuln"] == 0]
    val_v_sel = val_v.sample(n=min(1000, len(val_v)), random_state=seed)
    val_b_sel = val_b.sample(n=min(1000, len(val_b)), random_state=seed)
    val_sel = pd.concat([val_v_sel, val_b_sel], ignore_index=True).sample(frac=1.0, random_state=seed)
    val_records = [build_record(row) for _, row in val_sel.iterrows()]
    write_jsonl(val_records, f"{split_dir}/qlora_val_2k.jsonl")

    # Assert zero raw NVD JSON leakage in root_cause
    leaks = sum("[{'lang':" in r["messages"][2]["content"] for r in curated_records + val_records)
    print(f"Raw NVD JSON wrapper leaks remaining: {leaks}")

    def summarize(recs):
        v = [r for r in recs if r["is_vuln"] == 1]
        langs = {}
        for r in recs:
            langs[r["language"]] = langs.get(r["language"], 0) + 1
        return {
            "total": len(recs),
            "vuln": len(v),
            "benign": len(recs) - len(v),
            "vuln_with_exact_lines": sum(r["has_vuln_lines"] for r in v),
            "vuln_lines_pct": round(100.0 * sum(r["has_vuln_lines"] for r in v) / max(1, len(v)), 2),
            "by_language": langs,
        }

    report = {
        "unit_tests_filtered": {"train": int(tr_test_mask.sum()), "val": int(va_test_mask.sum())},
        "qlora_train_full": summarize(train_records),
        "qlora_train_curated_20k": summarize(curated_records),
        "qlora_val_2k": summarize(val_records),
    }
    with open(f"{report_dir}/qlora_dataset_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== QLoRA Dataset Summary ===")
    print(json.dumps(report, indent=2))

    print("\n=== Sample Training Targets ===")
    shown = {"c_vuln": False, "py_vuln": False, "benign": False}
    for r in curated_records:
        if not shown["c_vuln"] and r["is_vuln"] == 1 and r["language"] in ("C", "C++") and r["has_vuln_lines"] == 1:
            print("\n--- SAMPLE: C/C++ Vulnerable (with diff lines) ---")
            print(r["messages"][1]["content"][:450])
            print("TARGET:", r["messages"][2]["content"])
            shown["c_vuln"] = True
        elif not shown["py_vuln"] and r["is_vuln"] == 1 and r["language"] == "Python":
            print("\n--- SAMPLE: Python Vulnerable ---")
            print(r["messages"][1]["content"][:450])
            print("TARGET:", r["messages"][2]["content"])
            shown["py_vuln"] = True
        elif not shown["benign"] and r["is_vuln"] == 0:
            print("\n--- SAMPLE: Benign ---")
            print(r["messages"][1]["content"][:300])
            print("TARGET:", r["messages"][2]["content"])
            shown["benign"] = True
        if all(shown.values()):
            break


if __name__ == "__main__":
    main()
