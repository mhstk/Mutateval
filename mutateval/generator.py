# ──────────────────────────────────────────────────────────────────────────────
# generator.py
#
# Adapted from codes/model_evaluation/vllm_based/vllm_grid_search.py.
# Logic is identical; restructured to be self-contained inside benchmark/.
# ──────────────────────────────────────────────────────────────────────────────

import os
import json
import copy
import gc
from datetime import datetime
from tqdm import tqdm
import torch
from vllm import LLM, SamplingParams


class VLLMCodeGenerator:
    """Generates code samples for every HumanEval task using a vLLM-loaded model."""

    def __init__(self, config: dict, llm=None):
        self.model_name    = config["model_name"]
        self.lora_adapter  = config.get("lora_adapter", "") or None
        self.output_dir    = config.get("output_dir", "outputs/raw")
        self.output_filename = config.get("output_filename", None)
        self.dataset_path  = config["dataset_path"]
        self.prompt_file   = config["prompt_file"]
        self.k_value       = config.get("k_value", 10)
        self.max_new_tokens = config.get("max_new_tokens", 512)
        self.temperature   = config.get("temperature", 1.0)
        self.top_p         = config.get("top_p", 0.9)
        self.batch_size    = config.get("batch_size", 4)

        self.prompt_template = self._load_prompt_template(self.prompt_file)

        # Use a shared model instance if provided (grid search re-uses it)
        if llm is not None:
            self.llm = llm
        else:
            self.llm = self._load_model()

        self.generated_samples = []

        self.run_metadata = {
            "model_name":     self.model_name,
            "lora_adapter":   self.lora_adapter or "",
            "dataset_path":   self.dataset_path,
            "prompt_file":    self.prompt_file,
            "k_value":        self.k_value,
            "max_new_tokens": self.max_new_tokens,
            "do_sample":      True,
            "temperature":    self.temperature,
            "top_p":          self.top_p,
            "batch_size":     self.batch_size,
            "timestamp":      datetime.now().strftime("%Y%m%d_%H%M%S"),
        }

    # ── private helpers ───────────────────────────────────────────────────────

    def _load_model(self):
        kwargs = dict(
            model=self.model_name,
            tensor_parallel_size=1,
            dtype="float16",
            trust_remote_code=True,
        )
        if self.lora_adapter:
            kwargs["enable_lora"] = True
        return LLM(**kwargs)

    def _load_prompt_template(self, prompt_file):
        # If not an absolute/relative path, look inside mutateval/prompts/
        if "/" not in prompt_file and not os.path.exists(prompt_file):
            prompt_file = os.path.join(os.path.dirname(__file__), "prompts", prompt_file)
        with open(prompt_file, "r") as f:
            return f.read()

    def _prepare_prompt(self, task):
        return self.prompt_template.format(
            description=task.get("description", ""),
            original_code=task.get("canonical_solution", ""),
            test_code=task.get("test_code", ""),
            prompt=task.get("prompt", ""),
        )

    def _generate_batch(self, prompts):
        """Run vLLM inference: returns k outputs per prompt, in prompt order."""
        sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_new_tokens,
            n=self.k_value,
        )
        outputs = self.llm.generate(prompts, sampling_params)

        generated_texts = []
        for i, output in enumerate(outputs):
            for completion in output.outputs:
                full_text = prompts[i] + completion.text
                generated_texts.append(full_text)
        return generated_texts

    def _write_temp_log(self, temp_file, task_index, prompt, idx, output):
        temp_file.write(f"--- Task {task_index} | Output {idx} ---\n")
        temp_file.write(f"Prompt:\n{prompt}\n")
        temp_file.write(f"Generated Output:\n{output}\n\n")

    # ── public API ────────────────────────────────────────────────────────────

    def generate_code(self):
        with open(self.dataset_path, "r") as f:
            tasks = json.load(f)

        temp_dir = os.path.join(os.path.dirname(self.output_dir), "temp")
        os.makedirs(temp_dir, exist_ok=True)
        model_tag = self.model_name.split("/")[-1]
        fname_part = f"_{self.output_filename}" if self.output_filename else ""
        temp_path = os.path.join(
            temp_dir,
            f"temp_{model_tag}{fname_part}_{self.run_metadata['timestamp']}.txt"
        )

        print(f"  Temp log: {temp_path}")

        with open(temp_path, "w") as temp_file:
            temp_file.write("# Run Metadata\n")
            for key, val in self.run_metadata.items():
                temp_file.write(f"{key}: {val}\n")
            temp_file.write("\n# Generated Samples\n\n")

            start_time = datetime.now()

            for i in tqdm(range(0, len(tasks), self.batch_size),
                          desc="  Generating", unit="batch"):
                batch_tasks = tasks[i: i + self.batch_size]
                prompts = [self._prepare_prompt(task) for task in batch_tasks]
                generated_texts = self._generate_batch(prompts)

                for j, task in enumerate(batch_tasks):
                    task_index = i + j + 1
                    task_outputs = generated_texts[j * self.k_value: (j + 1) * self.k_value]
                    for idx, output in enumerate(task_outputs):
                        self.generated_samples.append({
                            "task_index":   task_index,
                            "prompt":       prompts[j],
                            "output_index": idx,
                            "output_text":  output,
                        })
                        self._write_temp_log(temp_file, task_index, prompts[j], idx, output)

        self.run_metadata["elapsed_time"] = str(datetime.now() - start_time)
        self.temp_path = temp_path

    def save_results(self, output_dir=None):
        output_dir = output_dir or self.output_dir
        os.makedirs(output_dir, exist_ok=True)

        model_tag = self.model_name.split("/")[-1]
        fname_part = f"_{self.output_filename}" if self.output_filename else ""
        filename = f"{model_tag}{fname_part}_{self.run_metadata['timestamp']}.json"
        output_path = os.path.join(output_dir, filename)

        with open(output_path, "w") as f:
            json.dump({"metadata": self.run_metadata, "samples": self.generated_samples}, f, indent=2)

        # Remove temp log once results are safely saved
        if hasattr(self, "temp_path") and os.path.exists(self.temp_path):
            os.remove(self.temp_path)

        print(f"  Raw output saved → {output_path}")
        return output_path

    def reset_for_new_run(self):
        """Clear generated samples and free GPU memory between grid-search runs."""
        self.generated_samples = []
        gc.collect()
        torch.cuda.empty_cache()


class GridSearchGenerator:
    """
    Sweeps temperature × top_p, loading the model only once.
    Writes all outputs into a single timestamped run directory.
    """

    def __init__(self, base_config: dict, param_grid: dict, run_dir: str):
        self.base_config = base_config
        self.param_grid  = param_grid
        self.run_dir     = run_dir
        self.llm         = None

    def _load_model(self):
        print(f"\n  Loading model: {self.base_config['model_name']}")
        lora = self.base_config.get("lora_adapter", "") or None
        kwargs = dict(
            model=self.base_config["model_name"],
            tensor_parallel_size=1,
            dtype="float16",
            trust_remote_code=True,
        )
        if lora:
            kwargs["enable_lora"] = True
        self.llm = LLM(**kwargs)
        print("  Model loaded.\n")

    def run(self):
        self._load_model()

        raw_dir = os.path.join(self.run_dir, "raw")
        temperatures = self.param_grid.get("temperatures", [self.base_config["temperature"]])
        top_p_values  = self.param_grid.get("top_p_values",  [self.base_config["top_p"]])

        raw_files = []
        for temp in temperatures:
            for top_p in top_p_values:
                run_config = copy.deepcopy(self.base_config)
                run_config["temperature"]    = temp
                run_config["top_p"]          = top_p
                run_config["output_dir"]     = raw_dir
                run_config["output_filename"] = f"temp{temp}_topp{top_p}"

                print(f"\n{'─'*50}")
                print(f"  temperature={temp}  top_p={top_p}")
                print(f"{'─'*50}")

                gen = VLLMCodeGenerator(run_config, llm=self.llm)
                gen.generate_code()
                path = gen.save_results()
                raw_files.append(path)
                gen.reset_for_new_run()
                del gen
                gc.collect()
                torch.cuda.empty_cache()

        return raw_files
