"""Unit and integration tests for LLM Instruction SFT and Base-vs-Tuned Prompt Benchmarking."""

from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from yamelias.cli.main import cli
from yamelias.cli.runner import run_pipeline
from yamelias.core.config import (
    LLMBenchmarkPrompt,
    LLMConfig,
    LLMPromptBenchmarkConfig,
)
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.llm.benchmark import (
    _assign_unique_prompt_ids,
    _generate_with_hf_model,
    evaluate_prompt_response,
    load_benchmark_prompts_file,
    run_prompt_benchmark,
    run_standalone_prompt_benchmark,
    verify_python_ast,
)
from yamelias.llm.formatting import format_instruction_prompt, truncate_instruction_prompt
from yamelias.report.engine import merge_reports
from yamelias.report.llm import render_prompt_benchmark_report


class _FakeTensor:
    def __init__(self, data: list[list[int]]) -> None:
        self._data = data
        self.shape = (len(data), len(data[0]) if data else 0)

    def to(self, _device: object) -> _FakeTensor:
        return self

    def __getitem__(self, item: object) -> _FakeTensor:
        if isinstance(item, tuple) and len(item) == 2:
            row_idx, col_slice = item
            row = self._data[row_idx][col_slice]
            return _Fake1DTensor(row)
        raise TypeError(item)


class _Fake1DTensor:
    def __init__(self, vals: list[int]) -> None:
        self._vals = list(vals)

    def __ne__(self, other: int) -> _FakeBoolTensor:
        return _FakeBoolTensor([v != other for v in self._vals])

    def numel(self) -> int:
        return len(self._vals)


class _FakeBoolTensor:
    def __init__(self, flags: list[bool]) -> None:
        self._flags = flags

    def sum(self) -> _FakeScalar:
        return _FakeScalar(sum(1 for f in self._flags if f))


class _FakeScalar:
    def __init__(self, v: int) -> None:
        self._v = v

    def item(self) -> int:
        return self._v


class _FakeDevice:
    type = "cpu"


class _FakeParam:
    device = _FakeDevice()


class _FakeTorch:
    @staticmethod
    def no_grad() -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()


class _FakeWordTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    model_max_length = 256

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [10 + (abs(hash(w)) % 1000) for w in text.split()]
        return ([2] + toks) if add_special_tokens else toks

    def decode(self, ids: object, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, _Fake1DTensor):
            vals = ids._vals
            if vals == [901, 902]:
                return "def is_prime(n): return False"
            if vals == [903, 904, 905]:
                return "```python\ndef is_prime(n):\n    return n > 1 and all(n % d for d in range(2, n))\n```"
            return " ".join(f"tok{v}" for v in vals)
        if isinstance(ids, list):
            return " ".join(f"w{i}" for i in range(len(ids)))
        return ""

    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 256) -> dict[str, _FakeTensor]:
        ids = self.encode(text, add_special_tokens=True)[:max_length]
        return {"input_ids": _FakeTensor([ids])}


class _FakePeftModel:
    def __init__(self) -> None:
        self.adapter_enabled = True
        self.calls: list[bool] = []

    def parameters(self):
        return iter([_FakeParam()])

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = prev

    def generate(self, input_ids: _FakeTensor, **kwargs: object) -> _FakeTensor:
        self.calls.append(self.adapter_enabled)
        prefix = list(input_ids._data[0])
        suffix = [903, 904, 905] if self.adapter_enabled else [901, 902]
        return _FakeTensor([prefix + suffix])


class TestLLMPromptBenchmarkAndSFT(unittest.TestCase):
    def test_config_validation_rules(self) -> None:
        # enabled=True requires at least one prompt
        with self.assertRaises(ValidationError):
            LLMPromptBenchmarkConfig(enabled=True, prompts=[])

        # Invalid regex rejected
        with self.assertRaises(ValidationError):
            LLMBenchmarkPrompt(prompt="Write code", expected_regex="[unclosed")

        # encoder_classification cannot run instruction_sft or prompt_benchmark
        with self.assertRaises(ValidationError):
            LLMConfig(mode="encoder_classification", task="instruction_sft")

        with self.assertRaises(ValidationError):
            LLMConfig(
                mode="encoder_classification",
                prompt_benchmark=LLMPromptBenchmarkConfig(
                    enabled=True,
                    prompts=[LLMBenchmarkPrompt(prompt="Hello")],
                ),
            )

        # Valid causal_qlora instruction_sft + prompt_benchmark accepted
        cfg = LLMConfig(
            enabled=True,
            mode="causal_qlora",
            task="instruction_sft",
            base_model="Qwen/Qwen3.5-4B",
            prompt_benchmark=LLMPromptBenchmarkConfig(
                enabled=True,
                prompts=[
                    LLMBenchmarkPrompt(
                        id="prime",
                        prompt="Write is_prime(n) in Python.",
                        check_python_syntax=True,
                        expected_functions=["is_prime"],
                    )
                ],
            ),
        )
        self.assertEqual(cfg.task, "instruction_sft")
        self.assertEqual(len(cfg.prompt_benchmark.prompts), 1)

    def test_static_ast_verification_never_executes_code(self) -> None:
        # Top-level RuntimeError proves ast.parse does NOT execute untrusted LLM output.
        code_with_side_effect = (
            "Here is the solution:\n"
            "```python\n"
            "raise RuntimeError('MUST_NOT_EXECUTE')\n"
            "def fibonacci(n):\n"
            "    return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)\n"
            "```\n"
        )
        ok, err, names = verify_python_ast(code_with_side_effect)
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertIn("fibonacci", names)

        spec = LLMBenchmarkPrompt(
            id="fib",
            prompt="Write fibonacci(n)",
            check_python_syntax=True,
            expected_functions=["fibonacci"],
            expected_keywords=["return", "fibonacci"],
            expected_regex=r"def\s+fibonacci\(",
            reference_output="def fibonacci(n): return n",
        )
        good_eval = evaluate_prompt_response(spec, code_with_side_effect)
        self.assertTrue(good_eval["passed"])
        self.assertTrue(good_eval["python_syntax_valid"])
        self.assertEqual(good_eval["expected_functions_hit_rate"], 1.0)
        self.assertGreater(good_eval["overall_score"], 0.8)

        bad_eval = evaluate_prompt_response(spec, "```python\ndef fibonacci(n:\n    return\n```")
        self.assertFalse(bad_eval["passed"])
        self.assertFalse(bad_eval["python_syntax_valid"])
        self.assertEqual(bad_eval["expected_functions_hit_rate"], 0.0)
        self.assertIn("SyntaxError", bad_eval["syntax_error"] or "")

        # Regression M1: deeply nested degenerate operator output must not crash with RecursionError
        # (valid Python that only some systems can parse: either answer is right, a crash is not)
        self.assertEqual(verify_python_ast("-" * 3000 + "1")[2], set())
        # (too deep for any system: must be rejected)
        ok_deep, err_deep, names_deep = verify_python_ast("-" * 100_000 + "1")
        self.assertFalse(ok_deep)
        self.assertIsNotNone(err_deep)
        self.assertEqual(names_deep, set())

        # Unclosed code fence (when generation stops at max_new_tokens) still parses cleanly
        ok_unclosed, err_unclosed, names_unclosed = verify_python_ast(
            "```python\ndef solve(x):\n    return x * 2"
        )
        self.assertTrue(ok_unclosed)
        self.assertIsNone(err_unclosed)
        self.assertIn("solve", names_unclosed)

    def test_prompt_id_disambiguation_and_cuda_peak_memory_preservation(self) -> None:
        # Regression M3: colliding explicit and auto IDs stay strictly unique
        paired = _assign_unique_prompt_ids(
            [
                LLMBenchmarkPrompt(id="a", prompt="p1"),
                LLMBenchmarkPrompt(id="a", prompt="p2"),
                LLMBenchmarkPrompt(id="a_2", prompt="p3"),
                LLMBenchmarkPrompt(id="", prompt="p4"),
                LLMBenchmarkPrompt(id="P4", prompt="p5"),
            ]
        )
        ids = [pid for pid, _ in paired]
        self.assertEqual(len(ids), len(set(ids)), f"Duplicate IDs generated: {ids}")

        # Regression B1: reset_peak_memory=False preserves CUDA training peak counter
        reset_calls: list[int] = []

        class _CudaDevice:
            type = "cuda"

        class _CudaParam:
            device = _CudaDevice()

        class _CudaTorch(_FakeTorch):
            class cuda:
                @staticmethod
                def reset_peak_memory_stats() -> None:
                    reset_calls.append(1)

        class _CudaPeftModel(_FakePeftModel):
            def parameters(self):
                return iter([_CudaParam()])

        bench_cfg = LLMPromptBenchmarkConfig(
            enabled=True,
            prompts=[LLMBenchmarkPrompt(id="p", prompt="Write code")],
        )
        with mock.patch("yamelias.llm.benchmark.peak_cuda_vram_mb", return_value=4096.0):
            _generate_with_hf_model(
                _CudaPeftModel(),
                _FakeWordTokenizer(),
                user_prompt="Write code",
                bench_cfg=bench_cfg,
                variant="tuned",
                torch_mod=_CudaTorch(),
                max_length=128,
                reset_peak_memory=False,
            )
            self.assertEqual(reset_calls, [])

            _generate_with_hf_model(
                _CudaPeftModel(),
                _FakeWordTokenizer(),
                user_prompt="Write code",
                bench_cfg=bench_cfg,
                variant="tuned",
                torch_mod=_CudaTorch(),
                max_length=128,
                reset_peak_memory=True,
            )
            self.assertEqual(reset_calls, [1])

    def test_truncate_instruction_prompt_preserves_response_boundary(self) -> None:
        tok = _FakeWordTokenizer()
        long_prompt = " ".join(f"word{i}" for i in range(400))
        trimmed = truncate_instruction_prompt(long_prompt, tok, max_length=64, reserve_tokens=16)
        formatted = format_instruction_prompt(trimmed)
        self.assertTrue(formatted.endswith("### Response:\n"))
        self.assertLessEqual(len(tok.encode(formatted)), 64)

    def test_peft_disable_adapter_toggles_base_vs_tuned_in_zero_extra_vram(self) -> None:
        fake_model = _FakePeftModel()
        tok = _FakeWordTokenizer()
        bench_cfg = LLMPromptBenchmarkConfig(
            enabled=True,
            compare_base_vs_tuned=True,
            prompts=[
                LLMBenchmarkPrompt(
                    id="prime_fn",
                    prompt="Write a Python function is_prime(n).",
                    check_python_syntax=True,
                    expected_functions=["is_prime"],
                    expected_keywords=["all("],
                )
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_prompt_benchmark(
                bench_cfg,
                variants=["base", "tuned"],
                output_dir=Path(tmp) / "pb",
                model=fake_model,
                tokenizer=tok,
                torch_mod=_FakeTorch(),
                max_length=128,
                base_model_name="Qwen/Qwen3.5-4B",
            )
            # First call ('base') ran with adapter disabled; second ('tuned') ran with adapter enabled
            self.assertEqual(fake_model.calls, [False, True])
            self.assertEqual(summary.summary_metrics["base_pass_rate"], 0.0)
            self.assertEqual(summary.summary_metrics["tuned_pass_rate"], 1.0)
            self.assertEqual(summary.summary_metrics["pass_rate_delta"], 1.0)
            self.assertGreater(summary.summary_metrics["score_delta"], 0.0)

    def test_end_to_end_instruction_sft_with_base_vs_tuned_prompt_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "coding_sft.parquet"
            df = pd.DataFrame(
                [
                    {"content": f"Write Python helper fn_{i}(x) returning x + {i}.", "target": f"def fn_{i}(x):\n    return x + {i}"}
                    for i in range(10)
                ]
            )
            df.to_parquet(corpus_path, index=False)

            cfg_dict = {
                "runtime": {
                    "n_jobs": 1,
                    "device": "cpu",
                    "experiments_dir": str(root / "experiments"),
                    "benchmark": True,
                },
                "storage": {"backend": "parquet", "path": str(corpus_path), "write_mode": "replace"},
                "llm": {
                    "enabled": True,
                    "mode": "causal_lora",
                    "task": "instruction_sft",
                    "base_model": "Qwen/Qwen3.5-4B",
                    "content_column": "content",
                    "target_column": "target",
                    "prompt_benchmark": {
                        "enabled": True,
                        "compare_base_vs_tuned": True,
                        "prompts": [
                            {
                                "id": "sort_fn",
                                "prompt": "Write a Python function quick_sort(arr).",
                                "check_python_syntax": True,
                                "expected_functions": ["quick_sort"],
                                "expected_keywords": ["return"],
                            },
                            {
                                "id": "sort_fn",
                                "prompt": "Write a Python function binary_search(arr, target).",
                                "check_python_syntax": True,
                                "expected_functions": ["binary_search"],
                            },
                        ],
                    },
                },
            }
            cfg_path = root / "llm_sft.yml"
            cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

            def _fake_sft_backend(**kwargs):
                return {
                    "eval_loss": 0.42,
                    "epoch_history": [{"step": 1, "epoch": 1.0, "train_loss": 0.75}],
                    "train_seconds": 1.2,
                    "eval_seconds": 0.2,
                    "train_subword_tokens": 512,
                    "eval_subword_tokens": 128,
                    "trainable_params": 2048,
                    "total_params": 100000,
                    "trainable_pct": 2.048,
                    "peak_vram_mb": None,
                }

            def _fake_bench_gen(prompt_text, variant, spec, bench_cfg):
                if variant == "base":
                    return {
                        "output": "def broken(:",
                        "latency_ms": 120.0,
                        "prompt_tokens": 20,
                        "output_tokens": 10,
                        "decode_tokens_per_sec": 35.0,
                    }
                fn_name = spec.expected_functions[0]
                return {
                    "output": f"```python\ndef {fn_name}(arr, target=None):\n    return arr\n```",
                    "latency_ms": 110.0,
                    "prompt_tokens": 20,
                    "output_tokens": 14,
                    "decode_tokens_per_sec": 48.0,
                }

            summary = run_pipeline(
                cfg_path,
                only_stage="llm",
                llm_backend_fn=_fake_sft_backend,
                llm_benchmark_generate_fn=_fake_bench_gen,
            )

            self.assertEqual(summary["llm_metrics"]["task"], "instruction_sft")
            self.assertAlmostEqual(summary["llm_metrics"]["eval_loss"], 0.42)
            self.assertIn("llm_prompt_benchmark", summary)
            pb = summary["llm_prompt_benchmark"]
            self.assertEqual(pb["base_pass_rate"], 0.0)
            self.assertEqual(pb["tuned_pass_rate"], 1.0)
            self.assertEqual(pb["pass_rate_delta"], 1.0)
            self.assertEqual(pb["prompts_evaluated"], 2)

            # Duplicate prompt IDs disambiguated cleanly in comparison CSV
            comp_csv = Path(summary["run_dir"]) / "llm" / "prompt_benchmark" / "prompt_benchmark_comparison.csv"
            comp_df = pd.read_csv(comp_csv)
            self.assertEqual(comp_df["prompt_id"].tolist(), ["sort_fn", "sort_fn_2"])

            # Report + merged viewer + manifest hashes
            llm_reports = [p for p in summary["reports"] if Path(p).parent.name == "llm"]
            self.assertEqual(len(llm_reports), 1)
            html_txt = Path(llm_reports[0]).read_text(encoding="utf-8")
            self.assertIn("Base vs. Fine-Tuned Prompt Comparison", html_txt)
            self.assertIn("LLM Prompt Benchmark", html_txt)
            merged = merge_reports([llm_reports[0]], output_dir=root / "merged")
            self.assertIn("LLM fine-tuning", merged.read_text(encoding="utf-8"))

            manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
            self.assertIn("llm:prompt_benchmark_prompt_benchmark_comparison.csv", manifest["artifacts"])

    def test_standalone_prompt_benchmark_and_cli_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts_yml = root / "prompts.yml"
            prompts_yml.write_text(
                yaml.safe_dump(
                    {
                        "prompts": [
                            {
                                "id": "prog1",
                                "prompt": "Write a Python function add(a, b).",
                                "check_python_syntax": True,
                                "expected_functions": ["add"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            bench_cfg = load_benchmark_prompts_file(prompts_yml)
            self.assertEqual(len(bench_cfg.prompts), 1)

            adapter_dir = root / "fake_adapter"
            adapter_dir.mkdir()
            res = run_standalone_prompt_benchmark(
                base_model="Qwen/Qwen3.5-4B",
                bench_cfg=bench_cfg,
                output_dir=root / "standalone_out",
                adapter_dir=adapter_dir,
                generate_fn=lambda p, v, s, c: "```python\ndef add(a, b):\n    return a + b\n```",
                render_report_fn=render_prompt_benchmark_report,
            )
            self.assertIsNotNone(res.report_path)
            self.assertTrue(res.report_path.exists())
            self.assertEqual(res.summary_metrics["variants_evaluated"], ["base", "tuned"])

            # Literal token in hf_token_env rejected without echo
            secret = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz012345"
            with self.assertRaises(ValueError) as tok_ctx:
                run_standalone_prompt_benchmark(
                    base_model="Qwen/Qwen3.5-4B",
                    bench_cfg=bench_cfg,
                    output_dir=root / "bad_tok",
                    hf_token_env=secret,
                )
            self.assertNotIn(secret, str(tok_ctx.exception))

            # Missing adapter dir raises YAM-DAT-008
            with self.assertRaises(DataError) as miss_ctx:
                run_standalone_prompt_benchmark(
                    base_model="Qwen/Qwen3.5-4B",
                    bench_cfg=bench_cfg,
                    output_dir=root / "miss_ad",
                    adapter_dir=root / "does_not_exist",
                )
            self.assertEqual(miss_ctx.exception.code, "YAM-DAT-008")

            # Missing optional deps raises YAM-RUN-010
            with mock.patch.dict("sys.modules", {"torch": None, "transformers": None}):
                with self.assertRaises(StepExecutionError) as dep_ctx:
                    run_standalone_prompt_benchmark(
                        base_model="Qwen/Qwen3.5-4B",
                        bench_cfg=bench_cfg,
                        output_dir=root / "no_deps",
                    )
            self.assertEqual(dep_ctx.exception.code, "YAM-RUN-010")

            # CLI input validation guards
            runner = CliRunner()
            bad_cli = runner.invoke(cli, ["llm", "benchmark", "--base-model", "Qwen/Qwen3.5-4B"])
            self.assertNotEqual(bad_cli.exit_code, 0)
            bad_toks = runner.invoke(
                cli,
                [
                    "llm",
                    "benchmark",
                    "--base-model",
                    "Qwen/Qwen3.5-4B",
                    "--prompt",
                    "Hello",
                    "--max-new-tokens",
                    "4",
                ],
            )
            self.assertNotEqual(bad_toks.exit_code, 0)

            bad_len = runner.invoke(
                cli,
                [
                    "llm",
                    "benchmark",
                    "--base-model",
                    "Qwen/Qwen3.5-4B",
                    "--prompt",
                    "Hello",
                    "--max-length",
                    "32",
                ],
            )
            self.assertNotEqual(bad_len.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
