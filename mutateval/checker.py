# ──────────────────────────────────────────────────────────────────────────────
# checker.py
#
# Copied verbatim from codes/dataset_creation/function_checker.py.
# IMPORTANT: Do NOT change the logic inside FunctionChecker — it is the
# canonical evaluation engine and any change would break metric consistency.
#
# The only difference from the original:
#   - `pandas` and `datasets` (HuggingFace) imports are guarded with
#     try/except so that the benchmark works without those heavy deps.
#     The FunctionChecker class itself does NOT use them.
#   - MBPP helper functions (prepare_function_test_pairs, load_mutated_json_files,
#     summarize, summarize_to_log, save_final_stats_json) and the __main__ block
#     are preserved at the bottom, but they are dead code for this benchmark.
# ──────────────────────────────────────────────────────────────────────────────

import ast
import re
import signal
import hashlib
import warnings
import json
import time
import traceback
from typing import List

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

try:
    from datasets import load_dataset
    _DATASETS_AVAILABLE = True
except ImportError:
    _DATASETS_AVAILABLE = False

essential_import = '''from typing import *\nimport typing\nimport numpy as np\nimport math\nfrom math import *\nimport random\nimport string\nimport itertools\nfrom itertools import *\nimport functools\nfrom functools import *\nimport operator\nimport collections\nfrom collections import *\nimport re\nimport json\nimport time\nfrom datetime import *\nimport statistics\nimport heapq\nimport bisect\nimport array\nimport struct\nimport zlib'''

class FunctionChecker:
    def __init__(self, timeout: int = 2):
        self.timeout = timeout
        self.checked_hashes = set()
        warnings.filterwarnings("ignore")
        signal.signal(signal.SIGALRM, self._timeout_handler)

    def _timeout_handler(self, signum, frame):
        raise TimeoutError("Function execution timed out.")

    def extract_function_name(self, code: str) -> str:
        match = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", code)
        if not match:
            raise ValueError("No function definition found.")
        return match.group(1)


    def extract_check_function(self, test_code) -> str:
        match = re.search(r"def check\(.*\):\n*(?:    .*\n)+", test_code)
        if match:
            return match.group(0)
        raise ValueError("No `check` function found in the test field.")


    def make_check_function(self, test_list: list, original_name: str) -> str:
        # print(original_name)
        pattern = rf'\b{re.escape(original_name)}\b'
        test_lines = ["    " + re.sub(pattern, 'candidate', t) for t in test_list]
        return "def check(candidate):\n" + "\n".join(test_lines)


    def is_code_correct_with_check_fnc(self, code: str, test_code: str) -> tuple[bool, str, str]:
        # print("[Start] Checking function", flush=True)
        lines = code.split("\n")
        filtered_lines = [line for line in lines if "input(" not in line.lower()]
        filtered_lines = [line for line in filtered_lines if "'__main__'" not in line.lower()]
        filtered_lines = [line for line in filtered_lines if "print(" not in line.lower()]
        code = "\n".join(filtered_lines)
        if not code.strip():
            return False, "EmptyCode", "Code string is empty."
        if len(code) > 100_000:
            return False, "CodeTooLarge", f"Code exceeds size limit ({len(code)} chars, likely infinite repetition)"
        try:
            # print("[1] Parsing user code", flush=True)
            t0 = time.time()
            parsed = ast.parse(code)
            func_code = ast.unparse(parsed).strip()
            # print(f"[1] Parsed in {time.time() - t0:.3f}s", flush=True)
        except SyntaxError as e:
            return False, "SyntaxError", f"Syntax error in code: {e}"
        except MemoryError:
            return False, "MemoryError", "Code too large to parse (likely infinite repetition)"

        shared_env = {}
        try:
            func_name = self.extract_function_name(code)
            exec(essential_import, shared_env)
            # print("[2] Executing user code", flush=True)
            t0 = time.time()
            signal.alarm(self.timeout)
            exec(code, shared_env)
            signal.alarm(0)
            # print(f"[2] Executed in {time.time() - t0:.3f}s", flush=True)
        except TimeoutError:
            return False, "TimeoutError", "Function definition exceeded time limit."
        except Exception as e:
            signal.alarm(0)
            return False, "DefinitionError", f"Error during function definition: {e}"
        finally:
            signal.alarm(0)

        try:
            # print("[3] Executing test code", flush=True)
            t0 = time.time()
            exec(test_code, shared_env)
            # print(f"[3] Executed test harness in {time.time() - t0:.3f}s", flush=True)
        except Exception as e:
            print(traceback.format_exc())
            return False, "TestHarnessError", f"Error during test harness setup: {e}"

        # Check if the function exists in the shared environment
        if func_name not in shared_env:
            return False, "FunctionNotFound", f"Function '{func_name}' not found in code"

        # Check if the check function exists
        if "check" not in shared_env:
            return False, "CheckFunctionNotFound", "The check() function was not defined in the test code"

        try:
            # print("[4] Running check() function", flush=True)
            t0 = time.time()

            # Use Queue to capture errors from child process
            from multiprocessing import Process, Queue
            result_queue = Queue()

            def run_check_in_process(code_str, test_code_str, func_name, result_queue):
                try:
                    # Recreate the environment in the child process
                    local_env = {}
                    exec(essential_import, local_env)
                    exec(code_str, local_env)
                    exec(test_code_str, local_env)

                    # Run the check function
                    check = local_env["check"]
                    user_func = local_env[func_name]
                    check(user_func)

                    result_queue.put(("success", None))
                except AssertionError as e:
                    result_queue.put(("assertion_error", str(e)))
                except Exception as e:
                    import traceback
                    result_queue.put(("runtime_error", f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"))

            p = Process(target=run_check_in_process, args=(code, test_code, func_name, result_queue))
            p.start()

            # Wait for the process to finish or timeout
            p.join(timeout=self.timeout)

            # Check if process is still alive (timed out)
            if p.is_alive():
                p.terminate()
                p.join()
                return False, "TimeoutError", "Function execution exceeded time limit."

            # Check if process completed successfully
            if p.exitcode == 0:
                # Get the result from the queue
                if not result_queue.empty():
                    result_type, error_msg = result_queue.get()
                    if result_type == "success":
                        # print(f"[4] check() passed in {time.time() - t0:.3f}s", flush=True)
                        return True, "Passed", "All tests passed."
                    elif result_type == "assertion_error":
                        return False, "AssertionError", f"Test assertion failed: {error_msg}"
                    elif result_type == "runtime_error":
                        return False, "RuntimeError", f"Runtime error in check function: {error_msg}"
                else:
                    return False, "RuntimeError", "No result returned from check function"
            else:
                # Process failed
                return False, "RuntimeError", f"Child process failed (exit code {p.exitcode})"

        except Exception as e:
            return False, "RuntimeError", f"Unexpected error in multiprocessing setup: {e}"

    def is_code_correct(self, code: str, test_assertions: list[str]) -> tuple[bool, str, str]:

        lines = code.split("\n")
        filtered_lines = [line for line in lines if all(
            kw not in line.lower() for kw in ["input(", "'__main__'", "print("])]
        code = "\n".join(filtered_lines)

        if not code.strip():
            return False, "EmptyCode", "Code string is empty."
        if len(code) > 100_000:
            return False, "CodeTooLarge", f"Code exceeds size limit ({len(code)} chars, likely infinite repetition)"

        try:
            parsed = ast.parse(code)
            code = ast.unparse(parsed).strip()
        except SyntaxError as e:
            return False, "SyntaxError", f"Syntax error in code: {e}"
        except MemoryError:
            return False, "MemoryError", "Code too large to parse (likely infinite repetition)"

        # 2. Shared environment
        shared_env = {}

        try:
            # Define the user code
            exec(code, shared_env)
        except Exception as e:
            return False, "DefinitionError", f"Error during function definition: {e}"

        # 3. Run each assertion line
        try:
            signal.alarm(self.timeout)
            for assertion in test_assertions:
                exec(assertion, shared_env)
            signal.alarm(0)
        except AssertionError as e:
            return False, "AssertionError", f"Test assertion failed: {e}"
        except TimeoutError as e:
            return False, "TimeoutError", "Function execution exceeded time limit."
        except Exception as e:
            return False, "RuntimeError", f"Unexpected runtime error: {e}"
        finally:
            signal.alarm(0)

        return True, "Passed", "All tests passed."


    def is_unique(self, code: str) -> bool:
        m = hashlib.sha256()
        m.update(code.encode())
        h = m.hexdigest()
        if h in self.checked_hashes:
            return False
        self.checked_hashes.add(h)
        return True

    def reset_hashes(self):
        self.checked_hashes.clear()

    def evaluate_batch(self, samples: list[dict]) -> list[dict]:
        """
        Each sample:
        {
            "code": str,
            "tests": list[str]
        }
        """
        results = []
        for sample in samples:
            try:
                func_name = self.extract_function_name(sample["code"])
                # test_code = self.extract_check_function(sample["tests"], func_name)
                is_correct, category, message = self.is_code_correct(sample["code"], sample["tests"])
                is_unique = False
                if is_correct:
                    is_unique = self.is_unique(sample["code"])
            except Exception as e:
                is_correct = False
                category = "PreprocessingError"
                message = str(e)
                is_unique = False

            results.append({
            "code": sample["code"],
            "is_correct": is_correct,
            "error_type": category,
            "message": message,
            "is_unique": is_unique,
            "task_id": sample.get("task_id"),
            "mutation_type": sample.get("mutation_type"),
            "filename": sample.get("filename")
        })

        return results
