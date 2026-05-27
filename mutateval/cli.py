"""
mutateval CLI — entry point registered as the `mutateval` command.

After `pip install -e .` (or `pip install git+...`), users run:
    mutateval --model my_model
    mutateval --config /path/to/mut_config.yaml --model my_model --no-grid
"""

import os
import sys
import json
import argparse
from datetime import datetime

import yaml

# Directory where this file lives — used to locate bundled data files
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_path(path: str, base_dir: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _build_run_config(cfg: dict, args, cfg_dir: str) -> dict:
    model          = args.model        or cfg.get("model", "")
    lora_adapter   = args.lora_adapter or cfg.get("lora_adapter", "") or ""
    k              = args.k            or cfg.get("k", 10)
    max_new_tokens = args.max_new_tokens or cfg.get("max_new_tokens", 512)
    batch_size     = args.batch_size   or cfg.get("batch_size", 4)
    prompt         = args.prompt       or cfg.get("prompt", "prompt_rewrite")
    limit          = args.limit        or cfg.get("limit", None)

    grid_search  = False if args.no_grid else cfg.get("grid_search", False)
    temperature  = args.temperature if args.temperature is not None else cfg.get("temperature", 0.8)
    top_p        = args.top_p       if args.top_p       is not None else cfg.get("top_p", 0.95)
    temperatures = cfg.get("temperatures", [0.4, 0.6, 0.8, 1.0])
    top_p_values = cfg.get("top_p_values",  [0.8, 0.9, 0.95])

    # Dataset: user can override in config; default falls back to bundled file
    dataset_cfg = cfg.get("dataset", "humaneval.json")
    if os.path.isabs(dataset_cfg):
        dataset = dataset_cfg
    elif os.path.exists(os.path.join(cfg_dir, dataset_cfg)):
        dataset = os.path.join(cfg_dir, dataset_cfg)
    else:
        dataset = os.path.join(_PKG_DIR, dataset_cfg)

    # humaneval_tests.json is always the bundled one
    humaneval_tests = os.path.join(_PKG_DIR, "humaneval_tests.json")

    if not model:
        print("ERROR: No model specified. Set 'model' in mut_config.yaml or pass --model.")
        sys.exit(1)
    if not os.path.exists(dataset):
        print(f"ERROR: Dataset not found: {dataset}")
        sys.exit(1)
    if not os.path.exists(humaneval_tests):
        print(f"ERROR: humaneval_tests.json not found at {humaneval_tests}")
        sys.exit(1)

    return {
        "model_name":      model,
        "lora_adapter":    lora_adapter,
        "dataset_path":    dataset,
        "humaneval_tests": humaneval_tests,
        "prompt_file":     prompt,
        "k_value":         k,
        "max_new_tokens":  max_new_tokens,
        "batch_size":      batch_size,
        "temperature":     temperature,
        "top_p":           top_p,
        "grid_search":     grid_search,
        "temperatures":    temperatures,
        "top_p_values":    top_p_values,
        "limit":           limit,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run directory
# ─────────────────────────────────────────────────────────────────────────────

def _create_run_directory(outputs_base: str, run_config: dict) -> str:
    run_id  = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(outputs_base, run_id)

    for sub in ("raw", "processed", "reports"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)

    run_info = {
        "run_id":        run_id,
        "timestamp":     datetime.now().strftime("%Y%m%d_%H%M%S"),
        "model_name":    run_config["model_name"],
        "lora_adapter":  run_config["lora_adapter"],
        "k_value":       run_config["k_value"],
        "grid_search":   run_config["grid_search"],
        "dataset_limit": run_config["limit"],
    }
    with open(os.path.join(run_dir, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    latest_link = os.path.join(outputs_base, "latest")
    if os.path.islink(latest_link) or os.path.exists(latest_link):
        os.remove(latest_link)
    os.symlink(run_id, latest_link, target_is_directory=True)

    print(f"\n{'='*60}")
    print(f"  Run ID : {run_id}")
    print(f"  Model  : {run_config['model_name']}")
    if run_config["lora_adapter"]:
        print(f"  LoRA   : {run_config['lora_adapter']}")
    print(f"  k      : {run_config['k_value']}")
    print(f"  Grid   : {run_config['grid_search']}")
    print(f"  Limit  : {run_config['limit'] or 'full dataset'}")
    print(f"{'='*60}\n")

    return run_dir


# ─────────────────────────────────────────────────────────────────────────────
# Dataset limit helper
# ─────────────────────────────────────────────────────────────────────────────

def _apply_limit(dataset_path: str, limit: int, run_dir: str) -> str:
    with open(dataset_path) as f:
        data = json.load(f)
    subset = data[:limit]
    subset_path = os.path.join(run_dir, f"dataset_subset_{limit}.json")
    with open(subset_path, "w") as f:
        json.dump(subset, f, indent=2)
    print(f"  Using first {limit} problems → {subset_path}")
    return subset_path


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline stages
# ─────────────────────────────────────────────────────────────────────────────

def _stage_generate(run_config: dict, run_dir: str) -> list:
    from mutateval.generator import VLLMCodeGenerator, GridSearchGenerator

    raw_dir = os.path.join(run_dir, "raw")
    print(f"\n{'─'*60}")
    print("  STAGE 1 — Generation")
    print(f"{'─'*60}")

    if run_config["grid_search"]:
        param_grid = {
            "temperatures": run_config["temperatures"],
            "top_p_values": run_config["top_p_values"],
        }
        searcher = GridSearchGenerator(run_config, param_grid, run_dir)
        raw_files = searcher.run()
    else:
        gen = VLLMCodeGenerator(run_config)
        gen.generate_code()
        path = gen.save_results(output_dir=raw_dir)
        raw_files = [path]

    print(f"\n  Generation done. {len(raw_files)} file(s) produced.")
    return raw_files


def _stage_clean(raw_files: list, run_dir: str) -> list:
    from mutateval.cleaner import GeneratedCodeCleaner

    processed_dir = os.path.join(run_dir, "processed")
    cleaner = GeneratedCodeCleaner()
    print(f"\n{'─'*60}")
    print("  STAGE 2 — Cleaning")
    print(f"{'─'*60}")

    cleaned_files = []
    for raw_file in raw_files:
        path = cleaner.process_file(raw_file, processed_dir)
        cleaned_files.append(path)

    print(f"\n  Cleaning done. {len(cleaned_files)} file(s) produced.")
    return cleaned_files


def _stage_evaluate(cleaned_files: list, run_dir: str, humaneval_tests: str) -> list:
    from mutateval.evaluator import evaluate_cleaned_outputs, build_report, save_report, print_summary

    reports_dir = os.path.join(run_dir, "reports")
    print(f"\n{'─'*60}")
    print("  STAGE 3 — Evaluation")
    print(f"{'─'*60}")

    reports = []
    for cleaned_file in cleaned_files:
        print(f"\n  Evaluating: {os.path.basename(cleaned_file)}")
        results, metadata = evaluate_cleaned_outputs(cleaned_file, humaneval_tests)
        report = build_report(cleaned_file, metadata, results)
        report_path = os.path.join(
            reports_dir,
            os.path.basename(cleaned_file).replace(".json", "_stats.json")
        )
        save_report(report, report_path)
        print_summary(report)
        reports.append(report)

    print(f"\n  Evaluation done. {len(reports)} report(s) produced.")
    return reports


def _print_final_summary(run_dir: str):
    from mutateval.evaluator import summarize_run
    summarize_run(
        os.path.join(run_dir, "reports"),
        os.path.join(run_dir, "run_info.json"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        prog="mutateval",
        description="MutateVal — benchmark LLMs on code mutation quality.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  mutateval --model codellama/CodeLlama-7b-Instruct-hf
  mutateval --model ./my_model --lora-adapter ./my_adapter
  mutateval --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --no-grid --limit 10
  mutateval --config /path/to/mut_config.yaml
        """
    )
    p.add_argument("--config",         type=str,   default=None,
                   help="Path to YAML config file (default: mut_config.yaml in cwd)")
    p.add_argument("--model",          type=str,   default=None,
                   help="HuggingFace model ID or local path")
    p.add_argument("--lora-adapter",   type=str,   default=None, dest="lora_adapter",
                   help="Path to LoRA adapter folder")
    p.add_argument("--k",              type=int,   default=None,
                   help="Samples per problem (default: 10)")
    p.add_argument("--max-new-tokens", type=int,   default=None, dest="max_new_tokens",
                   help="Max new tokens per sample (default: 512)")
    p.add_argument("--batch-size",     type=int,   default=None, dest="batch_size",
                   help="Batch size (default: 4)")
    p.add_argument("--prompt",         type=str,   default=None,
                   help="Prompt template name or path (default: prompt_rewrite)")
    p.add_argument("--limit",          type=int,   default=None,
                   help="Evaluate only the first N problems (quick testing)")
    p.add_argument("--no-grid",        action="store_true",
                   help="Disable grid search; run once with fixed temperature/top_p")
    p.add_argument("--temperature",    type=float, default=None,
                   help="Fixed temperature (with --no-grid, default: 0.8)")
    p.add_argument("--top-p",          type=float, default=None, dest="top_p",
                   help="Fixed top-p (with --no-grid, default: 0.95)")
    p.add_argument("--output-dir",     type=str,   default=None, dest="output_dir",
                   help="Where to write mutateval_outputs/ (default: current working directory)")
    return p.parse_args()


def main():
    args = _parse_args()

    # Config file: explicit > cwd/mut_config.yaml > pkg default mut_config.yaml
    if args.config:
        cfg_path = os.path.abspath(args.config)
    elif os.path.exists(os.path.join(os.getcwd(), "mut_config.yaml")):
        cfg_path = os.path.join(os.getcwd(), "mut_config.yaml")
    else:
        cfg_path = os.path.join(_PKG_DIR, "..", "mut_config.yaml")

    cfg_dir = os.path.dirname(os.path.abspath(cfg_path)) if os.path.exists(cfg_path) else os.getcwd()
    cfg = _load_config(cfg_path) if os.path.exists(cfg_path) else {}

    run_config = _build_run_config(cfg, args, cfg_dir)

    # Outputs go to --output-dir if given, else cwd
    outputs_base = os.path.join(args.output_dir or os.getcwd(), "mutateval_outputs")
    os.makedirs(outputs_base, exist_ok=True)

    run_dir = _create_run_directory(outputs_base, run_config)

    if run_config["limit"]:
        run_config["dataset_path"] = _apply_limit(
            run_config["dataset_path"], run_config["limit"], run_dir
        )

    raw_files     = _stage_generate(run_config, run_dir)
    cleaned_files = _stage_clean(raw_files, run_dir)
    _stage_evaluate(cleaned_files, run_dir, run_config["humaneval_tests"])

    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    _print_final_summary(run_dir)

    print(f"  All outputs → {run_dir}\n")


if __name__ == "__main__":
    main()
