# ──────────────────────────────────────────────────────────────────────────────
# evaluator.py
#
# Adapted from codes/model_evaluation/vllm_based/vllm_evaluate.py.
# Logic is identical; restructured to be self-contained inside benchmark/.
# FunctionChecker is imported from src/checker.py (no external dependency).
# ──────────────────────────────────────────────────────────────────────────────

import ast
import json
import os

from mutateval.checker import FunctionChecker


def _normalize(code: str) -> str:
    """AST-normalize code so whitespace/formatting differences don't matter."""
    try:
        return ast.unparse(ast.parse(code)).strip()
    except Exception:
        return code.strip()


def _is_identical_to_canonical(code: str, canonical_solution: str, prompt: str) -> bool:
    """
    Return True if the generated code is functionally identical to the
    canonical solution. We compare AST-normalized forms so that trivial
    reformatting doesn't count as a mutation.

    `prompt` contains the function signature — we prepend it to
    canonical_solution because HumanEval stores only the body there.
    """
    canonical_full = prompt.rstrip() + "\n" + canonical_solution
    return _normalize(code) == _normalize(canonical_full)


def evaluate_cleaned_outputs(cleaned_json_path: str, humaneval_path: str):
    """
    Evaluate cleaned code outputs against HumanEval test cases.

    Args:
        cleaned_json_path : path to a *_cleaned.json file produced by cleaner.py
        humaneval_path    : path to HumanEval.json (the one with the 'test' field)

    Returns:
        (results, metadata)
          results  : list of per-sample dicts
          metadata : generation metadata dict from the cleaned file
    """
    with open(cleaned_json_path, "r") as f:
        cleaned_data = json.load(f)

    with open(humaneval_path, "r") as f:
        humaneval_tasks = json.load(f)

    checker = FunctionChecker()
    results = []

    for sample in cleaned_data.get("samples", []):
        code         = sample["cleaned_code"]
        task_index   = sample["task_index"]
        output_index = sample["output_index"]

        if sample["function_name"] == "unknown_function":
            results.append({
                "task_index":   task_index,
                "output_index": output_index,
                "status":       "Function_not_found",
                "message":      "Function_not_found",
                "passed":       False,
                "unique":       False,
                "code":         "not_found",
            })
            continue

        task = humaneval_tasks[task_index - 1]

        # v2: reject samples that are identical to the canonical solution
        if _is_identical_to_canonical(code, task["canonical_solution"], task["prompt"]):
            results.append({
                "task_index":   task_index,
                "output_index": output_index,
                "status":       "NotMutated",
                "message":      "Generated code is identical to the canonical solution.",
                "passed":       False,
                "unique":       False,
                "code":         code,
            })
            continue

        try:
            test_code = checker.extract_check_function(task["test"])
        except Exception as e:
            print(f"  [SKIP] Task {task_index} — no valid test cases: {e}")
            continue

        is_correct, status, message = checker.is_code_correct_with_check_fnc(code, test_code)
        is_unique = False
        if is_correct:
            is_unique = checker.is_unique(code)

        results.append({
            "task_index":   task_index,
            "output_index": output_index,
            "status":       status,
            "message":      message,
            "passed":       is_correct,
            "unique":       is_unique,
            "code":         code,
        })

    return results, cleaned_data.get("metadata", {})


def get_stats(results: list):
    """
    Calculate metrics from a list of per-sample evaluation results.

    Metrics:
      pass@k   — fraction of tasks with ≥ 1 correct solution
      var@k    — avg uniqueness ratio for tasks that have ≥ 1 unique solution
      mutate@k — pass@k × var@k

    Returns:
        (task_stats, pass_at_k, var_at_k, mutate_at_k)
    """
    task_stats = {}
    for entry in results:
        tid = entry["task_index"]
        task_stats.setdefault(tid, {"total": 0, "correct": 0, "unique": 0})
        task_stats[tid]["total"] += 1
        if entry["passed"]:
            task_stats[tid]["correct"] += 1
            if entry["unique"]:
                task_stats[tid]["unique"] += 1

    pass_at_k = (
        len([t for t in task_stats.values() if t["correct"] > 0])
        / len(task_stats)
    )

    tasks_with_unique = [t for t in task_stats.values() if t["unique"] > 0]
    var_at_k = (
        sum(t["unique"] / t["total"] for t in tasks_with_unique)
        / max(len(tasks_with_unique), 1)
    )

    mutate_at_k = pass_at_k * var_at_k

    return task_stats, pass_at_k, var_at_k, mutate_at_k


def build_report(cleaned_file: str, metadata: dict, results: list) -> dict:
    """Build the full stats report dict."""
    _, pass_at_k, var_at_k, mutate_at_k = get_stats(results)
    return {
        "cleaned_file": cleaned_file,
        "pass_at_k":    pass_at_k,
        "var_at_k":     var_at_k,
        "mutate_at_k":  mutate_at_k,
        "metadata":     metadata,
        "samples":      results,
    }


def save_report(report: dict, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved → {output_path}")


def print_summary(report: dict):
    """Print a one-line summary for a single cleaned file."""
    m = report["metadata"]
    print(
        f"  temp={m.get('temperature', '?'):<4}  "
        f"top_p={m.get('top_p', '?'):<5}  │  "
        f"pass@k={report['pass_at_k']:.4f}  "
        f"var@k={report['var_at_k']:.4f}  "
        f"mutate@k={report['mutate_at_k']:.4f}"
    )


def summarize_run(reports_dir: str, run_info_path: str = None):
    """
    Print a summary table of all *_stats.json files in reports_dir.
    Equivalent to summarize_results.py in the original pipeline.
    """
    from glob import glob

    report_files = sorted(glob(os.path.join(reports_dir, "*_stats.json")))
    if not report_files:
        print(f"  No report files found in {reports_dir}")
        return

    if run_info_path and os.path.exists(run_info_path):
        with open(run_info_path) as f:
            run_info = json.load(f)
        print(f"\n{'='*70}")
        print(f"  Run:      {run_info.get('run_id', 'N/A')}")
        print(f"  Model:    {run_info.get('model_name', 'N/A')}")
        print(f"  k:        {run_info.get('k_value', 'N/A')}")
        print(f"  Limit:    {run_info.get('dataset_limit', 'None (full dataset)')}")

    rows = []
    for rf in report_files:
        with open(rf) as f:
            d = json.load(f)
        rows.append(d)

    rows.sort(key=lambda r: (
        r["metadata"].get("temperature", 0),
        r["metadata"].get("top_p", 0),
    ))

    print(f"\n{'='*60}")
    print(f"  {'temp':<6}  {'top_p':<6}  {'pass@k':>8}  {'var@k':>8}  {'mutate@k':>10}")
    print(f"  {'─'*6}  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*10}")
    for r in rows:
        m = r["metadata"]
        print(
            f"  {m.get('temperature', '?'):<6}  {m.get('top_p', '?'):<6}  "
            f"{r['pass_at_k']:>8.4f}  {r['var_at_k']:>8.4f}  "
            f"{r['mutate_at_k']:>10.4f}"
        )

    print(f"\n  Total configurations: {len(rows)}")


    best_pass   = max(rows, key=lambda r: r["pass_at_k"])
    best_var    = max(rows, key=lambda r: r["var_at_k"])
    best_mutate = max(rows, key=lambda r: r["mutate_at_k"])

    print(f"\n  Best pass@k   : {best_pass['pass_at_k']:.4f}"
          f"  (temp={best_pass['metadata'].get('temperature')}, top_p={best_pass['metadata'].get('top_p')})")
    print(f"  Best var@k    : {best_var['var_at_k']:.4f}"
          f"  (temp={best_var['metadata'].get('temperature')}, top_p={best_var['metadata'].get('top_p')})")
    print(f"  Best mutate@k : {best_mutate['mutate_at_k']:.4f}"
          f"  (temp={best_mutate['metadata'].get('temperature')}, top_p={best_mutate['metadata'].get('top_p')})")
    print(f"{'='*60}\n")
