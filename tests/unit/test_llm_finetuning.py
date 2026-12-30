import json
import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from yamelias.cli.llm import llm_cli
from yamelias.cli.runner import run_pipeline
from yamelias.colab.runner import ColabStepRunner
from yamelias.core.config import (
    LLMConfig,
    LLMLoRAConfig,
    LLMQLoRAConfig,
    RuntimeConfig,
    load_and_validate_config,
)
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.manifest import sha256_file
from yamelias.core.words import normalized_text_hash
from yamelias.llm.formatting import (
    format_classification_prompt,
    format_sft_example,
    parse_predicted_label,
    truncate_text_for_prompt,
)
from yamelias.llm.pipeline import _require_llm_deps, _resolve_precision, run_llm_finetuning
from yamelias.report.charts import build_llm_training_curve_chart
from yamelias.report.engine import merge_reports


class TestLLMFineTuningPhase4(unittest.TestCase):
    def test_llm_config_validation_and_token_env_guard(self):
        # Valid env var name accepted
        cfg = LLMConfig(enabled=True, base_model="distilbert-base-uncased", hf_token_env="HF_TOKEN")
        self.assertEqual(cfg.hf_token_env, "HF_TOKEN")

        # Regression B1: literal hf_... token rejected AND NEVER echoed in error message or cause
        secret_tok = "hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ012345"
        with self.assertRaises(ValidationError) as v_ctx:
            LLMConfig(enabled=True, hf_token_env=secret_tok)
        self.assertNotIn(secret_tok, str(v_ctx.exception))
        self.assertNotIn("012345", str(v_ctx.exception))

        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = Path(tmp) / "bad_tok.yml"
            bad_cfg.write_text(
                yaml.safe_dump({"llm": {"enabled": True, "hf_token_env": secret_tok}}),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as c_ctx:
                load_and_validate_config(bad_cfg)
            self.assertNotIn(secret_tok, str(c_ctx.exception))
            self.assertNotIn("012345", str(c_ctx.exception))
            self.assertIsNone(c_ctx.exception.__cause__)

        # Empty base_model rejected
        with self.assertRaises(ValidationError):
            LLMConfig(enabled=True, base_model="   ")

        # causal_qlora requires lora.enabled=True and qlora.load_in_4bit=True
        with self.assertRaises(ValidationError):
            LLMConfig(enabled=True, mode="causal_qlora", lora=LLMLoRAConfig(enabled=False))
        with self.assertRaises(ValidationError):
            LLMConfig(enabled=True, mode="causal_qlora", qlora=LLMQLoRAConfig(load_in_4bit=False))
        with self.assertRaises(ValidationError):
            LLMConfig(enabled=True, mode="causal_lora", lora=LLMLoRAConfig(enabled=False))

        # Null target_modules coerced cleanly
        lora = LLMLoRAConfig.model_validate({"target_modules": None})
        self.assertEqual(lora.target_modules, [])

    def test_prompt_formatting_and_deterministic_label_parsing(self):
        prompt = format_classification_prompt("Vaccines are safe", ["fake", "real"])
        self.assertIn("Allowed labels: [fake, real]", prompt)
        self.assertTrue(prompt.endswith("### Label:\n"))

        p_prefix, target = format_sft_example("Vaccines are safe", "real", ["fake", "real"])
        self.assertEqual(p_prefix, prompt)
        self.assertEqual(target, "real")

        # Exact, quoted, multiline, overlapping boundary, and unparsed cases
        self.assertEqual(parse_predicted_label("REAL", ["fake", "real"]), "real")
        self.assertEqual(parse_predicted_label('"fake."', ["fake", "real"]), "fake")
        self.assertEqual(
            parse_predicted_label("real\nBecause clinical trials confirm it.", ["fake", "real"]),
            "real",
        )
        # Longest boundary match prevents 'real' from hijacking 'partially_real'
        self.assertEqual(
            parse_predicted_label("This claim is partially_real overall.", ["real", "partially_real", "fake"]),
            "partially_real",
        )
        # Hallucinated label returns None
        self.assertIsNone(parse_predicted_label("I am not sure about this article.", ["fake", "real"]))
        self.assertIsNone(parse_predicted_label("", ["fake", "real"]))

        # Regression B2: long text truncation trims document body ONLY so '### Label:' always survives
        class _WordTokenizer:
            def encode(self, text: str, add_special_tokens: bool = True) -> list[str]:
                toks = text.split()
                return (["<bos>"] + toks) if add_special_tokens else toks

            def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:
                return " ".join(t for t in ids if not (skip_special_tokens and t == "<bos>"))

        tok = _WordTokenizer()
        long_article = " ".join(f"word{i}" for i in range(400))
        trimmed = truncate_text_for_prompt(
            long_article,
            tok,
            ["fake", "real"],
            max_length=64,
            reserve_tokens=4,
        )
        final_prompt = format_classification_prompt(trimmed, ["fake", "real"])
        self.assertTrue(final_prompt.endswith("### Label:\n"))
        self.assertLessEqual(len(tok.encode(final_prompt, add_special_tokens=True)) + 4, 64)
        self.assertIn("word0", final_prompt)
        self.assertNotIn("word399", final_prompt)

    def test_missing_deps_qlora_cpu_guard_and_precision_resolution(self):
        # Missing optional packages raise structured YAM-RUN-010
        with mock.patch("builtins.__import__", side_effect=ImportError("no module")):
            with self.assertRaises(StepExecutionError) as ctx:
                _require_llm_deps("causal_qlora", require_peft=True)
        self.assertEqual(ctx.exception.code, "YAM-RUN-010")
        self.assertIn("yamelias[llm]", ctx.exception.hint or "")

        # causal_qlora on CPU fails loudly with YAM-RUN-010
        df = pd.DataFrame(
            [{"title": f"r{i}", "content": f"real text {i}", "label": "real"} for i in range(6)]
            + [{"title": f"f{i}", "content": f"fake text {i}", "label": "fake"} for i in range(6)]
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(StepExecutionError) as ctx_cpu:
                run_llm_finetuning(
                    df,
                    LLMConfig(enabled=True, mode="causal_qlora", base_model="Qwen/Qwen2.5-1.5B-Instruct", elements=12),
                    RuntimeConfig(n_jobs=1, random_state=42, device="cpu"),
                    output_dir=tmp,
                )
        self.assertEqual(ctx_cpu.exception.code, "YAM-RUN-010")
        self.assertIn("CUDA", ctx_cpu.exception.cause)

        # Precision resolution on CPU vs CUDA (with fake torch module)
        fake_torch = types.SimpleNamespace(
            float32="fp32",
            float16="fp16",
            bfloat16="bf16",
            cuda=types.SimpleNamespace(is_bf16_supported=lambda: True),
        )
        self.assertEqual(_resolve_precision("auto", torch_mod=fake_torch, device="cpu"), (False, False, "fp32"))
        self.assertEqual(_resolve_precision("auto", torch_mod=fake_torch, device="cuda"), (False, True, "bf16"))
        self.assertEqual(_resolve_precision("fp16", torch_mod=fake_torch, device="cuda"), (True, False, "fp16"))

    def test_end_to_end_llm_stage_causal_unparsed_metrics_report_benchmark_and_colab(self):
        self.assertIsNone(build_llm_training_curve_chart([]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "news.csv"
            rows = []
            for i in range(15):
                rows.append(
                    {
                        "title": f"clinical {i}",
                        "content_text": f"hospital peer reviewed vaccine medical study evidence {i}",
                        "label": "real",
                    }
                )
                rows.append(
                    {
                        "title": f"hoax {i}",
                        "content_text": f"secret miracle scam rumor fake conspiracy potion {i}",
                        "label": "fake",
                    }
                )
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            cfg_path = root / "llm_cfg.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {
                            "n_jobs": 1,
                            "random_state": 42,
                            "experiments_dir": str(root / "exp"),
                            "device": "cpu",
                            "benchmark": True,
                        },
                        "storage": {
                            "backend": "parquet",
                            "path": str(root / "corpus.parquet"),
                            "write_mode": "replace",
                        },
                        "preprocessing": {
                            "enabled": True,
                            "datasets": [
                                {
                                    "file": str(csv_path),
                                    "config": {"filter_english": False, "remove_stopwords": False},
                                }
                            ],
                        },
                        "llm": {
                            "enabled": True,
                            "mode": "causal_lora",
                            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                            "elements": 30,
                            "test_size": 0.2,
                            "epochs": 2,
                            "batch_size": 4,
                            "hf_token_env": "TEST_HF_SECRET_VAR",
                        },
                    }
                ),
                encoding="utf-8",
            )

            seen_tokens: list[str | None] = []

            def _fake_llm_backend(*, split, config, runtime, device, adapter_dir, hf_token):
                seen_tokens.append(hf_token)
                adapter_dir.mkdir(parents=True, exist_ok=True)
                (adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
                (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter-weights")
                y_test = split.y_test.tolist()
                # Inject 1 unparsed prediction (-1) to verify honest macro-F1 & failure reporting
                y_pred = list(y_test)
                y_pred[0] = -1
                return {
                    "y_train_pred": split.y_train.tolist(),
                    "y_test_pred": y_pred,
                    "epoch_history": [
                        {"step": 5, "epoch": 1.0, "train_loss": 0.62, "eval_loss": 0.55},
                        {"step": 10, "epoch": 2.0, "train_loss": 0.24, "eval_loss": 0.31},
                    ],
                    "train_seconds": 1.2,
                    "eval_seconds": 0.4,
                    "train_subword_tokens": 2400,
                    "eval_subword_tokens": 600,
                    "decode_subword_tokens": 48,
                    "decode_seconds": 0.4,
                    "unparsed_predictions": 1,
                    "trainable_params": 1_200_000,
                    "total_params": 494_000_000,
                    "trainable_pct": 0.2429,
                    "peak_vram_mb": 4120.5,
                }

            with mock.patch.dict(os.environ, {"TEST_HF_SECRET_VAR": "hf_super_secret_do_not_leak"}):
                out = run_pipeline(cfg_path, detect_language=False, llm_backend_fn=_fake_llm_backend)

            # Secret passed at runtime, NEVER persisted to meta/manifest/report
            self.assertEqual(seen_tokens, ["hf_super_secret_do_not_leak"])
            run_dir = Path(out["run_dir"])
            meta_text = (run_dir / "llm" / "llm_meta.json").read_text(encoding="utf-8")
            manifest_text = Path(out["manifest"]).read_text(encoding="utf-8")
            self.assertNotIn("hf_super_secret_do_not_leak", meta_text)
            self.assertNotIn("hf_super_secret_do_not_leak", manifest_text)

            # Metrics, unparsed handling, and SHA-256 artifacts verified
            self.assertEqual(out["llm_metrics"]["unparsed_predictions"], 1)
            self.assertEqual(out["llm_metrics"]["decode_tokens_per_sec"], 120.0)
            self.assertEqual(out["llm_metrics"]["train_subword_tokens_per_sec"], 2000.0)
            manifest = json.loads(manifest_text)
            self.assertIn("llm:meta", manifest["artifacts"])
            self.assertIn("llm:metrics", manifest["artifacts"])
            self.assertIn("llm:adapter_adapter_config.json", manifest["artifacts"])
            self.assertIn("llm:adapter_adapter_model.safetensors", manifest["artifacts"])

            # Benchmark recorded true subword/decode stats in benchmark.json
            bench = json.loads(Path(out["benchmark"]).read_text(encoding="utf-8"))
            llm_stage = next(s for s in bench["stages"] if s["stage"] == "llm")
            self.assertEqual(llm_stage["extra"]["decode_tokens_per_sec"], 120.0)

            # LLM HTML Report renders KPI cards, training curve, unparsed warning, and merges cleanly
            llm_rep_path = next(p for p in out["reports"] if "llm" in Path(p).parts)
            llm_html = Path(llm_rep_path).read_text(encoding="utf-8")
            self.assertIn("LLM Fine-Tuning Report", llm_html)
            self.assertIn("120.0 decode tok/s", llm_html)
            self.assertIn("__unparsed__", llm_html)
            merged_html = merge_reports([llm_rep_path], output_dir=root / "merged").read_text(encoding="utf-8")
            self.assertIn("LLM fine-tuning", merged_html)

            # Colab step packer supports stage="llm" and auto-injects [llm] extra into notebook
            bundle = ColabStepRunner().pack_step_bundle(
                cfg_path, stage="llm", output_dir=root / "colab_llm"
            )
            nb_text = bundle.notebook_path.read_text(encoding="utf-8")
            self.assertIn("'--only', 'llm'", nb_text)
            self.assertIn(".[optuna,embeddings,llm]", nb_text)
            self.assertTrue((bundle.bundle_dir / "corpus_snapshot.parquet").is_file())


def _fake_sft_backend(calls: list[dict]):
    """Stand in for training: remember what it received."""

    def _train(**kwargs):
        calls.append(kwargs)
        return {"eval_loss": 0.5, "epoch_history": [{"step": 1, "epoch": 1.0, "train_loss": 0.7}]}

    return _train


class TestLLMRawData(unittest.TestCase):
    """``llm.data``: a raw file that skips the cleaning of the shared corpus."""

    ANSWERS = [f"The ANSWER, number {i}: see https://x.org!" for i in range(12)]

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        questions = [f"What is item {i}?" for i in range(12)]
        # The same prompts again, written differently: they must not reach both sides of the split.
        rows = {"q": [*questions, *(f"  what  IS item {i}? " for i in range(12))], "a": self.ANSWERS * 2}
        pd.DataFrame(rows).to_csv(self.root / "qa.csv", index=False)
        news = [{"title": f"t{i}", "content_text": f"hospital vaccine study {i}", "label": "real"} for i in range(8)]
        pd.DataFrame(news).to_csv(self.root / "news.csv", index=False)

    def write_config(self, *, data: dict | None = None, **llm) -> Path:
        content = {
            "runtime": {"n_jobs": 1, "experiments_dir": str(self.root / "exp"), "device": "cpu", "benchmark": True},
            "storage": {"backend": "parquet", "path": str(self.root / "corpus.parquet")},
            "preprocessing": {
                "enabled": True,
                "datasets": [
                    {"file": str(self.root / "news.csv"), "config": {"filter_language": False, "remove_stopwords": False}}
                ],
            },
            "llm": {
                "enabled": True,
                "task": "instruction_sft",
                "mode": "causal_lora",
                "data": {"file": str(self.root / "qa.csv"), "prompt_column": "q", "target_column": "a"} | (data or {}),
                **llm,
            },
        }
        path = self.root / "pipeline.yml"
        path.write_text(yaml.safe_dump(content), encoding="utf-8")
        return path

    def check_pairs(self, call: dict) -> None:
        train, test = call["train_pairs"], call["eval_pairs"]
        self.assertEqual(sorted(answer for _, answer in train + test), sorted(self.ANSWERS))
        seen = [{normalized_text_hash(None, prompt) for prompt, _ in side} for side in (train, test)]
        self.assertTrue(seen[0] and seen[1])
        self.assertEqual(seen[0] & seen[1], set())

    def test_instruction_sft_runs_in_a_pipeline_with_preprocessing(self) -> None:
        calls: list[dict] = []
        out = run_pipeline(self.write_config(), detect_language=False, llm_backend_fn=_fake_sft_backend(calls))
        self.check_pairs(calls[0])
        self.assertEqual(out["corpus_rows"], 8)
        self.assertEqual(out["llm_metrics"]["task"], "instruction_sft")
        self.assertEqual(len([path for path in out["reports"] if "llm" in Path(path).parts and Path(path).is_file()]), 1)
        manifest = json.loads(Path(out["manifest"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["model_metadata"]["llm_data_sha256"], sha256_file(self.root / "qa.csv"))
        bench = json.loads(Path(out["benchmark"]).read_text(encoding="utf-8"))
        stage = next(s for s in bench["stages"] if s["stage"] == "llm")
        self.assertEqual(stage["docs_processed"], 24)
        self.assertGreater(stage["corpus_tokens"], 0)

    def test_only_llm_needs_no_stored_corpus(self) -> None:
        calls: list[dict] = []
        config = self.write_config()
        (self.root / "news.csv").unlink()  # the other steps are not run, so their files are not needed
        out = run_pipeline(config, only_stage="llm", llm_backend_fn=_fake_sft_backend(calls))
        self.check_pairs(calls[0])
        self.assertFalse((self.root / "corpus.parquet").exists())
        manifest = json.loads(Path(out["manifest"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["input_hash"], sha256_file(self.root / "qa.csv"))

    def test_classification_reads_its_own_columns(self) -> None:
        rows = [{"text": f"text number {i}", "kind": "ab"[i % 2]} for i in range(12)]
        pd.DataFrame(rows).to_json(self.root / "kinds.json", orient="records")
        data = {"file": str(self.root / "kinds.json"), "prompt_column": "text", "label_column": "kind"}
        classes = []

        def _train(*, split, **_kwargs):
            classes.extend(split.label_encoder.classes_)
            return {"y_test_pred": split.y_test, "y_train_pred": split.y_train}

        run_pipeline(self.write_config(data=data, task="classification"), only_stage="llm", llm_backend_fn=_train)
        self.assertEqual(classes, ["a", "b"])

    def test_a_missing_file_is_found_before_running(self) -> None:
        config = self.write_config(data={"file": str(self.root / "nope.csv")})
        with self.assertRaises(ConfigError) as caught:
            load_and_validate_config(config, check_files=True)
        self.assertEqual((caught.exception.code, caught.exception.origin), ("YAM-CFG-006", "llm.data.file"))
        load_and_validate_config(config, check_files=False)
        for stage in (None, "llm"):
            with self.subTest(stage=stage), self.assertRaises(ConfigError) as caught:
                run_pipeline(config, only_stage=stage, detect_language=False)
            self.assertEqual(caught.exception.code, "YAM-CFG-006")
        run_pipeline(config, only_stage="preprocessing", detect_language=False)  # it does not use that file

    def test_missing_columns_are_found_before_opening_the_model(self) -> None:
        for change, task in (
            ({"target_column": "nope"}, "instruction_sft"),
            ({"prompt_column": "nope"}, "instruction_sft"),
            ({"label_column": "nope"}, "classification"),
            ({"prompt_column": "nope", "label_column": "a"}, "classification"),
        ):
            with (
                self.subTest(change=change, task=task),
                mock.patch("yamelias.llm.pipeline._check_model") as check_model,
                mock.patch("yamelias.llm.pipeline._require_llm_deps") as libraries,
                self.assertRaises(DataError) as caught,
            ):
                run_pipeline(self.write_config(data=change, task=task), only_stage="llm")
            self.assertEqual(caught.exception.code, "YAM-DAT-003")
            check_model.assert_not_called()
            libraries.assert_not_called()

    def test_settings_are_strict_and_columns_have_defaults(self) -> None:
        for bad in ({}, {"file": "  "}, {"file": "x.csv", "colum": "a"}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                LLMConfig(data=bad)
        config = LLMConfig(content_column="c", target_column="t", data={"file": "x.csv", "label_column": "l"})
        used = config.with_data_columns()
        self.assertEqual(
            (used.title_column, used.content_column, used.target_column, used.label_column), ("title", "c", "t", "l")
        )
        self.assertNotIn("data", LLMConfig().model_dump())  # the manifests of other runs do not change

    def test_the_step_command_accepts_it(self) -> None:
        def invoke(*args: str) -> dict:
            result = CliRunner().invoke(llm_cli, [*args, "--json"])
            return json.loads(result.stdout)

        config = str(self.write_config())
        with mock.patch("yamelias.llm.pipeline._check_model"):
            result = invoke("--step-config", config, "--check")
            self.assertEqual((result["status"], result["train_rows"], result["test_rows"]), ("ok", 10, 2), result)
            # --input wins over the file of the settings, and keeps its columns.
            pd.DataFrame({"q": list("abcdef"), "a": list("abcdef")}).to_csv(self.root / "other.csv", index=False)
            result = invoke("--step-config", config, "--input", str(self.root / "other.csv"), "--check")
            self.assertEqual((result["train_rows"], result["test_rows"]), (5, 1), result)
            options = (f"data.file={self.root / 'qa.csv'}", "content_column=q", "target_column=a")
            task = ("--set", "task=instruction_sft", "--set", "mode=causal_lora")
            result = invoke(*task, *(part for option in options for part in ("--set", option)), "--check")
            self.assertEqual(result["train_rows"], 10, result)
        self.assertEqual(invoke("--check")["error"]["origin"], "--input")

    def test_the_step_command_saves_the_file_that_was_used(self) -> None:
        config, out = str(self.write_config()), self.root / "out"
        shutil.copy(self.root / "qa.csv", self.root / "other.csv")
        args = ["--step-config", config, "--input", str(self.root / "other.csv"), "--output-dir", str(out), "--json"]
        with (
            mock.patch("yamelias.llm.pipeline._check_model"),
            mock.patch("yamelias.llm.pipeline._run_hf_instruction_sft_backend", return_value={"eval_loss": 0.5}),
        ):
            result = CliRunner().invoke(llm_cli, args)
            self.assertEqual(result.exit_code, 0, result.output)
            saved = yaml.safe_load((out / "settings.yml").read_text(encoding="utf-8"))
            self.assertEqual(saved["llm"]["data"]["file"], str(self.root / "other.csv"))
            again = CliRunner().invoke(llm_cli, ["--step-config", str(out / "settings.yml"), "--output-dir", str(out)])
            self.assertEqual(again.exit_code, 0, again.output)


if __name__ == "__main__":
    unittest.main()
