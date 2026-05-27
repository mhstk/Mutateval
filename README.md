# MutateVal

**A benchmark for evaluating LLMs on code mutation quality.**

MutateVal measures how well a language model can rewrite a Python function with a *different* implementation that still passes all tests — not just generate correct code, but generate *diverse* correct code. This is useful for evaluating models fine-tuned for code mutation or transformation tasks.

---

## Installation

### From GitHub (recommended)

```bash
pip install git+https://github.com/mhstk/Mutateval.git
```

### For development (local editable install)

```bash
git clone https://github.com/mhstk/Mutateval.git
cd Mutateval
pip install -e .
```

After install, the `mutateval` command is available anywhere in your terminal.

---

## Quickstart

```bash
mutateval --model codellama/CodeLlama-7b-Instruct-hf
```

That's it. MutateVal runs all three stages automatically (generate → clean → evaluate) and prints a summary table at the end. All outputs are saved to `outputs/run_<timestamp>/` in your current directory.

---

## Usage

```bash
# Run with a HuggingFace model
mutateval --model codellama/CodeLlama-7b-Instruct-hf

# Run with a local model directory (weights + tokenizer saved together)
mutateval --model /path/to/my_model

# Run with a LoRA adapter on top of a base model
mutateval --model /path/to/base_model --lora-adapter /path/to/adapter

# Quick smoke-test: 10 problems, no grid search
mutateval --model my_model --limit 10 --no-grid

# Use a custom config file
mutateval --config /path/to/mut_config.yaml

# Override temperature and top-p
mutateval --model my_model --no-grid --temperature 0.7 --top-p 0.9

# Write outputs to a specific directory
mutateval --model my_model --output-dir /data/results
```

Full options:

```
--config          Path to YAML config file
--model           HuggingFace model ID or local path
--lora-adapter    Path to LoRA adapter folder
--k               Samples per problem (default: 10)
--max-new-tokens  Max new tokens per sample (default: 512)
--batch-size      Batch size — reduce if GPU OOM (default: 4)
--prompt          Prompt template: prompt_rewrite | prompt_instruct | prompt_minimal
--limit           Only evaluate first N problems (for quick testing)
--no-grid         Disable grid search, use fixed temperature/top-p
--temperature     Fixed temperature (with --no-grid, default: 0.8)
--top-p           Fixed top-p (with --no-grid, default: 0.95)
--output-dir      Where to write outputs/ (default: current directory)
```

---

## Configuration

For repeated runs on the same model, create a `mut_config.yaml`:

```yaml
model: "codellama/CodeLlama-7b-Instruct-hf"
lora_adapter: ""

k: 10
max_new_tokens: 512
batch_size: 4
prompt: "prompt_rewrite"

grid_search: false
temperature: 0.8
top_p: 0.95

# Grid search values (used when grid_search: true)
temperatures: [0.4, 0.6, 0.8, 1.0]
top_p_values: [0.8, 0.9, 0.95]

limit: null
```

Then run:

```bash
mutateval --config mut_config.yaml
```

---

## Prompt templates

| Name | Description | Best for |
|---|---|---|
| `prompt_rewrite` | Shows the original function + tests, asks for a different implementation | Instruction-tuned and fine-tuned models |
| `prompt_instruct` | Minimal: transform the code while keeping the same results | Fine-tuned models |
| `prompt_minimal` | Just the problem description, no original code | Base completion models |

---

## Metrics

| Metric | Definition |
|---|---|
| **pass@k** | Fraction of problems where the model produced at least 1 correct solution |
| **var@k** | Average uniqueness ratio among problems with at least 1 unique correct solution |
| **mutate@k** | `pass@k x var@k` — combined correctness and diversity score |

> **Note:** A generated solution that is identical to the original canonical solution is automatically rejected and not counted as correct, regardless of whether it passes the tests. This ensures the benchmark measures actual mutation ability, not copying.

---

## Output structure

```
mutateval_outputs/
├── latest -> run_20260527_143012/     <- symlink to most recent run
└── run_20260527_143012/
    ├── run_info.json                  <- run metadata (model, k, params)
    ├── raw/                           <- raw model outputs
    ├── processed/                     <- cleaned function bodies
    └── reports/                       <- evaluation reports (*_stats.json)
```

Each `_stats.json` report contains:
- Overall metrics: `pass_at_k`, `var_at_k`, `mutate_at_k`
- Generation metadata: model, temperature, top_p, k, elapsed time
- Per-sample results: status, passed, unique, and the actual generated code

---

## Upgrading

```bash
pip install --upgrade git+https://github.com/mhstk/Mutateval.git
```

---

## License

MIT
