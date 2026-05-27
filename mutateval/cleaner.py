# ──────────────────────────────────────────────────────────────────────────────
# cleaner.py
#
# Adapted from codes/model_evaluation/vllm_based/vllm_clean.py.
# Logic is identical; restructured to be self-contained inside benchmark/.
# ──────────────────────────────────────────────────────────────────────────────

import os
import json
import re


class GeneratedCodeCleaner:
    """Extracts clean function bodies from raw model output."""

    def clean_code_text(self, code_text: str, prompt: str):
        """
        Given a raw model output and the prompt that produced it,
        return (function_name, cleaned_code).
        """
        if "=== YOUR TASK ===" in prompt:
            func_name = self._extract_function_name(prompt[prompt.find("=== YOUR TASK ==="):])
        else:
            func_name = self._extract_function_name(prompt)

        out_token_flag = False
        if "### Transformed Code" in code_text:
            code_text = code_text[code_text.find("### Transformed Code"):]
            out_token_flag = True

        if "Transformed Code:" in code_text:
            code_text = code_text[code_text.find("Transformed Code:"):]
            out_token_flag = True

        pattern = r"def " + re.escape(func_name)
        matches = list(re.finditer(pattern, code_text))

        if matches:
            if not out_token_flag and len(matches) > 1:
                second_match_start = matches[1].start()
                code_text = code_text[second_match_start:]
            return func_name, self._extract_function_body(code_text, func_name)
        return "unknown_function", "not_found"

    def _extract_function_name(self, code_text: str) -> str:
        match = re.search(r"def (\w+)\(", code_text)
        return match.group(1) if match else "unknown_function"

    def _extract_function_body(self, full_text: str, function_name: str) -> str:
        try:
            def_index = full_text.find(f'def {function_name}(')
            if def_index == -1:
                return full_text.strip()

            # Find end of function signature (the colon)
            signature_end = def_index
            while signature_end < len(full_text) and full_text[signature_end] != ':':
                signature_end += 1
            signature_end += 1  # include the colon

            raw_sig = full_text[def_index:signature_end]
            single_line_sig = ' '.join(raw_sig.split())

            leading_spaces = len(full_text[def_index:]) - len(full_text[def_index:].lstrip())

            lines = full_text[signature_end:].split('\n')
            function_lines = [single_line_sig]

            for line in lines:
                stripped = line.lstrip()
                if not stripped:
                    function_lines.append(line)
                    continue

                current_indent = len(line) - len(stripped)

                if current_indent <= leading_spaces and not stripped.startswith("#"):
                    break

                function_lines.append(line)

            return '\n'.join(function_lines).strip()

        except Exception as e:
            return f"# Error extracting function body: {e}\n{full_text.strip()}"

    def process_file(self, raw_filepath: str, processed_dir: str) -> str:
        """
        Clean all samples in raw_filepath and write to processed_dir.
        Returns the path to the cleaned output file.
        """
        if not os.path.exists(raw_filepath):
            raise FileNotFoundError(f"Raw file not found: {raw_filepath}")

        with open(raw_filepath, "r") as f:
            data = json.load(f)

        cleaned_samples = []
        for sample in data.get("samples", []):
            output_code = sample.get("output_text", "")
            func_name, cleaned_code = self.clean_code_text(output_code, sample.get("prompt", ""))
            cleaned_samples.append({
                "task_index":    sample.get("task_index"),
                "output_index":  sample.get("output_index"),
                "prompt":        sample.get("prompt"),
                "function_name": func_name,
                "cleaned_code":  cleaned_code,
            })

        cleaned_data = {
            "metadata": data.get("metadata", {}),
            "samples":  cleaned_samples,
        }

        os.makedirs(processed_dir, exist_ok=True)
        output_filename = os.path.basename(raw_filepath).replace(".json", "_cleaned.json")
        output_path = os.path.join(processed_dir, output_filename)

        with open(output_path, "w") as f:
            json.dump(cleaned_data, f, indent=2)

        print(f"  Cleaned output saved → {output_path}")
        return output_path
