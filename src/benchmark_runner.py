
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Set

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

TEST_FUNC_RE = re.compile(
    r"(?m)(?:^\s*(?:async\s+)?def\s+test_\w+\s*\(|\bTEST(?:_F|_P)?\s*\(|\b(?:EXPECT|ASSERT)_(?:EQ|NE|TRUE|FALSE|CALL|THAT|THROW|LT|GT|LE|GE)\s*\(|\bclass\s+Test\w+|\bMock[A-Z]\w*\s*\()"
)

CPPCHECK_IGNORE_IDS = {
    "syntaxError",
    "internalError",
    "unmatchedSuppression",
    "missingInclude",
    "missingIncludeSystem",
    "toomanyconfigs",
    "checkersReport",
    "normalCheckLevelMaxBranches",
}

CPPCHECK_STRICT_SEVERITIES = {"error", "warning"}


def build_locked_test_set(split_dir: str, n_total: int = 2000, seed: int = 42) -> pd.DataFrame:
    out_path = f"{split_dir}/test_full_ast_v2.parquet"
    if os.path.exists(out_path):
        print(f"Using existing locked benchmark set: {out_path}")
        return pd.read_parquet(out_path)

    df = pd.read_parquet(f"{split_dir}/test_full_ast.parquet")
    mask_keep = (
        (~df["code"].map(lambda c: bool(TEST_FUNC_RE.search(str(c)))))
        & (df["nloc_sanitized"] >= 3)
        & (df["sanitized_code"].str.len() <= 4500)
    )
    filt = df[mask_keep].reset_index(drop=True)

    # Stratified sample preserving real-world (language x is_vuln) proportions
    strata = filt["effective_language"].astype(str) + "_" + filt["is_vuln"].astype(str)
    parts = []
    for _, grp in filt.groupby(strata):
        k = max(1, int(round(len(grp) / len(filt) * n_total)))
        parts.append(grp.sample(n=min(k, len(grp)), random_state=seed))

    bench = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if len(bench) > n_total:
        bench = bench.iloc[:n_total].reset_index(drop=True)

    bench.to_parquet(out_path, index=False, compression="snappy")
    print(f"Created locked benchmark set: {out_path} | shape={bench.shape}")
    return bench


def run_cppcheck_batches(
    rows: pd.DataFrame,
    work_dir: str,
    chunk_size: int = 250,
    timeout_sec: int = 90,
) -> Dict[int, Dict]:
    """Run cppcheck --xml in chunks on C/C++ snippets."""
    results = {
        idx: {"strict_pred": 0, "broad_pred": 0, "syntax_error": 0, "cwes": set(), "ids": set()}
        for idx in rows.index
    }

    indices = list(rows.index)
    n_jobs = str(min(2, os.cpu_count() or 2))

    for start in range(0, len(indices), chunk_size):
        batch_idxs = indices[start : start + chunk_size]
        batch_dir = os.path.join(work_dir, f"cpp_batch_{start}")
        os.makedirs(batch_dir, exist_ok=True)

        file_to_idx: Dict[str, int] = {}
        for idx in batch_idxs:
            lang = rows.at[idx, "effective_language"]
            ext = ".cpp" if lang == "C++" else ".c"
            fname = f"s_{idx}{ext}"
            fpath = os.path.join(batch_dir, fname)
            with open(fpath, "w", encoding="utf-8", errors="replace") as f:
                f.write(str(rows.at[idx, "code"]))
            file_to_idx[fname] = idx

        cmd = [
            "cppcheck",
            "--enable=warning,style,performance,portability",
            "--inconclusive",
            "--suppress=missingIncludeSystem",
            "--suppress=missingInclude",
            "--xml",
            "--xml-version=2",
            f"-j{n_jobs}",
            batch_dir,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            xml_blob = proc.stderr
        except subprocess.TimeoutExpired:
            print(f"  [warn] cppcheck batch {start} timed out after {timeout_sec}s")
            continue
        finally:
            shutil.rmtree(batch_dir, ignore_errors=True)

        m = re.search(r"<results\b.*</results>", xml_blob, flags=re.DOTALL)
        if not m:
            continue

        try:
            root = ET.fromstring(m.group(0))
        except ET.ParseError:
            continue

        for err in root.findall(".//error"):
            err_id = err.attrib.get("id", "")
            sev = err.attrib.get("severity", "").lower()
            cwe = err.attrib.get("cwe", "")

            loc_files: Set[str] = set()
            for loc in err.findall("location"):
                lf = os.path.basename(loc.attrib.get("file", ""))
                if lf in file_to_idx:
                    loc_files.add(lf)

            for lf in loc_files:
                idx = file_to_idx[lf]
                if err_id == "syntaxError":
                    results[idx]["syntax_error"] = 1
                    continue
                if err_id in CPPCHECK_IGNORE_IDS or sev == "information":
                    continue
                results[idx]["broad_pred"] = 1
                results[idx]["ids"].add(err_id)
                if sev in CPPCHECK_STRICT_SEVERITIES:
                    results[idx]["strict_pred"] = 1
                if cwe:
                    results[idx]["cwes"].add(f"CWE-{cwe}")

    return results


def run_bandit_batch(rows: pd.DataFrame, work_dir: str) -> Dict[int, Dict]:
    """Run bandit -f json on Python snippets."""
    results = {
        idx: {"strict_pred": 0, "broad_pred": 0, "syntax_error": 0, "cwes": set(), "ids": set()}
        for idx in rows.index
    }
    if len(rows) == 0:
        return results

    py_dir = os.path.join(work_dir, "py_batch")
    os.makedirs(py_dir, exist_ok=True)
    out_json = os.path.join(work_dir, "bandit_out.json")

    file_to_idx: Dict[str, int] = {}
    for idx in rows.index:
        fname = f"s_{idx}.py"
        fpath = os.path.join(py_dir, fname)
        with open(fpath, "w", encoding="utf-8", errors="replace") as f:
            f.write(str(rows.at[idx, "code"]))
        file_to_idx[fname] = idx

    cmd = ["bandit", "-r", py_dir, "-f", "json", "-o", out_json, "-q"]
    subprocess.run(cmd, capture_output=True, text=True)

    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        for err in data.get("errors", []):
            fname = os.path.basename(err.get("filename", ""))
            if fname in file_to_idx:
                results[file_to_idx[fname]]["syntax_error"] = 1

        for issue in data.get("results", []):
            fname = os.path.basename(issue.get("filename", ""))
            if fname not in file_to_idx:
                continue
            idx = file_to_idx[fname]
            sev = str(issue.get("issue_severity", "")).upper()
            results[idx]["broad_pred"] = 1
            results[idx]["ids"].add(str(issue.get("test_id", "")))
            if sev in ("MEDIUM", "HIGH"):
                results[idx]["strict_pred"] = 1
            cwe_obj = issue.get("issue_cwe") or {}
            if cwe_obj.get("id"):
                results[idx]["cwes"].add(f"CWE-{cwe_obj['id']}")

    shutil.rmtree(py_dir, ignore_errors=True)
    return results


def compute_metrics(y_true: List[int], y_pred: List[int], syntax_errs: List[int]) -> Dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tp = sum(1 for t, pr in zip(y_true, y_pred) if t == 1 and pr == 1)
    fp = sum(1 for t, pr in zip(y_true, y_pred) if t == 0 and pr == 1)
    fn = sum(1 for t, pr in zip(y_true, y_pred) if t == 1 and pr == 0)
    tn = sum(1 for t, pr in zip(y_true, y_pred) if t == 0 and pr == 0)
    n = len(y_true)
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
        "syntax_valid_rate": round(1.0 - (sum(syntax_errs) / max(1, n)), 4),
    }


def main():
    base = "/content/drive/MyDrive/PEFT-Sec"
    split_dir = f"{base}/05_splits"
    report_dir = f"{base}/06_reports"
    os.makedirs(report_dir, exist_ok=True)

    t0 = time.time()
    bench = build_locked_test_set(split_dir, n_total=2000, seed=42)

    work_dir = tempfile.mkdtemp(prefix="peft_sec_bench_")
    try:
        cpp_rows = bench[bench["effective_language"].isin(["C", "C++"])]
        py_rows = bench[bench["effective_language"] == "Python"]

        print(f"Scanning {len(cpp_rows)} C/C++ functions with Cppcheck...")
        cpp_res = run_cppcheck_batches(cpp_rows, work_dir)

        print(f"Scanning {len(py_rows)} Python functions with Bandit...")
        py_res = run_bandit_batch(py_rows, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    merged = {**cpp_res, **py_res}
    bench["static_tool"] = bench["effective_language"].map(lambda l: "Bandit" if l == "Python" else "Cppcheck")
    bench["static_pred_strict"] = [merged[i]["strict_pred"] for i in bench.index]
    bench["static_pred_broad"] = [merged[i]["broad_pred"] for i in bench.index]
    bench["static_syntax_error"] = [merged[i]["syntax_error"] for i in bench.index]
    bench["static_cwes"] = [",".join(sorted(merged[i]["cwes"])) for i in bench.index]
    bench["static_rule_ids"] = [",".join(sorted(merged[i]["ids"])) for i in bench.index]

    preds_path = f"{report_dir}/static_baseline_preds.parquet"
    bench.to_parquet(preds_path, index=False, compression="snappy")

    metrics = {
        "benchmark_file": "test_full_ast_v2.parquet",
        "elapsed_sec": round(time.time() - t0, 1),
        "tiers": {},
    }

    for mode, col in [("strict_high_med", "static_pred_strict"), ("broad_all_rules", "static_pred_broad")]:
        metrics["tiers"][mode] = {
            "overall": compute_metrics(
                bench["is_vuln"].tolist(),
                bench[col].tolist(),
                bench["static_syntax_error"].tolist(),
            )
        }
        for lang in ["C", "C++", "Python"]:
            sub = bench[bench["effective_language"] == lang]
            metrics["tiers"][mode][lang] = compute_metrics(
                sub["is_vuln"].tolist(),
                sub[col].tolist(),
                sub["static_syntax_error"].tolist(),
            )

    metrics_path = f"{report_dir}/static_baseline_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nDone in {metrics['elapsed_sec']}s. Saved to {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
