# Changelog

All notable changes to MutateVal will be documented here.

## [0.1.0] — 2026-05-27

### Added
- Initial release as an installable Python package
- Three-stage pipeline: generation → cleaning → evaluation
- vLLM-based code generation with grid search over temperature × top_p
- `FunctionChecker` evaluation engine with multiprocessing and timeout safety
- Three metrics: pass@k, var@k, mutate@k
- LoRA adapter support
- `mutateval` CLI command
- `NotMutated` filter: generated code identical to the canonical solution is rejected (not counted as correct)
- Bundled HumanEval dataset and test cases (164 problems)
- Three prompt templates: `prompt_rewrite`, `prompt_instruct`, `prompt_minimal`
- Timestamped run directories with `outputs/latest` symlink
