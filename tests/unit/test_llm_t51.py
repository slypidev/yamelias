"""``llm.update``, the training switches and the presets: which settings are used, and what really gets trained."""

from __future__ import annotations

import contextlib
import inspect
import json
import re
import tempfile
import types
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from yamelias.cli.llm import llm_cli
from yamelias.cli.main import cli
from yamelias.cli.runner import run_pipeline
from yamelias.cli.workflow_worker import execute_job_request
from yamelias.core import llm_presets
from yamelias.core.config import LLMConfig, LLMLoRAConfig, LLMUpdateConfig, RuntimeConfig
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.llm_presets import LLM_PRESETS, LLMPreset, find_preset
from yamelias.llm.common import (
    _build_training_args,
    _freeze_all_but,
    _switch_args,
    check_switch_libraries,
    oft_config_class,
    validation_rows,
)
from yamelias.llm.pipeline import _check_model, plan_llm, run_llm_finetuning

HAS_LIBRARIES = all(find_spec(name) for name in ("torch", "transformers", "peft", "accelerate"))
PRESETS = ("starter", "balanced", "low_vram", "max_quality", "long_text")


def reload(config: LLMConfig) -> LLMConfig:
    """Save the settings as YAML and read them again."""
    return LLMConfig(**yaml.safe_load(yaml.safe_dump(config.model_dump(mode="json"))))


def fake_backend(*, split, **_kwargs) -> dict:
    return {
        "y_test_pred": split.y_test, "y_train_pred": split.y_train, "epoch_history": [{"epoch": 1.0, "train_loss": 0.5}],
    }  # fmt: skip


def news(rows: int = 24) -> pd.DataFrame:
    """Texts that a tiny model can tell apart. ``n<i>`` says which row each one is."""
    kinds = {"real": "study hospital trial", "fake": "miracle secret potion"}
    labels = ["real", "fake"] * (rows // 2)
    return pd.DataFrame({"content": [f"n{i} {kinds[label]}" for i, label in enumerate(labels)], "label": labels})


class TestPresets(unittest.TestCase):
    def test_settings_without_the_new_options_do_not_change(self) -> None:
        config = LLMConfig()
        self.assertEqual((config.preset, config.update, config.update_method), (None, None, "lora"))
        self.assertEqual(LLMConfig(lora={"enabled": False}).update_method, "full")
        self.assertFalse({"preset", "preset_version", "update", "data"} & set(config.model_dump()))
        self.assertEqual(config.preset_info(), {})

    def test_every_preset_is_valid_versioned_and_changes_only_what_it_says(self) -> None:
        self.assertEqual({preset.name for preset in LLM_PRESETS}, set(PRESETS))
        default = LLMConfig().model_dump()
        for name in PRESETS:
            with self.subTest(name):
                config, preset = LLMConfig(preset=name), find_preset(name)
                self.assertRegex(preset.version, r"^\d{4}-\d{2}")
                self.assertTrue(preset.description)
                info = config.preset_info()
                self.assertEqual((info["preset_version"], info["preset_overrides"]), (preset.version, []))
                used = config.model_dump()
                changed = {key for key in default if used[key] != default[key]}
                said = {*preset.settings, *preset.lora_settings}
                self.assertLessEqual(changed, said)
                for key in said & {"learning_rate", "epochs", "max_length", "batch_size"}:
                    self.assertEqual(used[key], {**preset.settings, **preset.lora_settings}[key])

    def test_what_the_user_writes_always_wins(self) -> None:
        config = LLMConfig(
            preset="max_quality", epochs=2, lora={"r": 4}, early_stopping={"patience": 7}, update={"lora_variant": "dora"}
        )
        self.assertEqual((config.epochs, config.lora.r, config.lora.alpha), (2, 4, 16))
        self.assertEqual((config.early_stopping.enabled, config.early_stopping.patience), (True, 7))
        self.assertEqual((config.update.method, config.update.lora_variant), ("lora", "dora"))
        self.assertEqual(
            sorted(config.preset_info()["preset_overrides"]),
            ["early_stopping.patience", "epochs", "lora.r", "update.lora_variant"],
        )
        # Also when the value is the default one, or the group is already an object.
        self.assertEqual(LLMConfig(preset="starter", epochs=2.0).epochs, 2.0)
        self.assertEqual(LLMConfig(preset="starter", lora=LLMLoRAConfig(r=16)).lora.model_dump(include={"r", "alpha"}), {"r": 16, "alpha": 16})

    def test_values_for_lora_are_not_used_by_other_methods(self) -> None:
        for change in ({"update": {"method": "full"}}, {"update": {"method": "oft"}}, {"lora": {"enabled": False}}):
            with self.subTest(change=change):
                config = LLMConfig(preset="max_quality", **change)
                self.assertEqual((config.learning_rate, config.lora_variant), (2e-5, "standard"))
                self.assertEqual((config.epochs, config.preset_info()["preset_overrides"]), (8.0, []))
                self.assertEqual(reload(config), config)

    def test_a_preset_does_not_hide_a_contradiction(self) -> None:
        with self.assertRaisesRegex(ValidationError, "requires llm.lora.enabled"):
            LLMConfig(preset="starter", mode="causal_lora", lora={"enabled": False})

    def test_saved_settings_repeat_even_if_the_preset_changes(self) -> None:
        saved = LLMConfig(preset="max_quality", mode="causal_lora", epochs=2)
        self.assertEqual(reload(saved), saved)
        for version in ("2026-12", "2030-01"):  # changed in place, or replaced by another version
            other = LLMPreset("max_quality", version, "x", {"epochs": 50.0, "optimizer": "sgd"}, {"lora": {"r": 99}})
            with self.subTest(version), mock.patch.object(llm_presets, "LLM_PRESETS", (other,)):
                again = reload(saved)
                self.assertEqual(again.model_dump(), saved.model_dump())
                self.assertEqual(again.preset_version, "2026-12")
                again.preset_info()

    def test_a_version_can_be_chosen(self) -> None:
        newer = LLMPreset("starter", "2030-01", "x", {"epochs": 9.0})
        with mock.patch.object(llm_presets, "LLM_PRESETS", (*LLM_PRESETS, newer)):
            self.assertEqual(LLMConfig(preset="starter").epochs, 9.0)
            self.assertEqual(LLMConfig(preset="starter", preset_version="2026-12").epochs, 1.0)
        with self.assertRaisesRegex(ValidationError, "no such version.*2026-12"):
            LLMConfig(preset="starter", preset_version="1999-01")
        with self.assertRaisesRegex(ValidationError, "needs a preset"):
            LLMConfig(preset_version="2026-12")
        for wrong in ("huge", ["starter"], 3):
            with self.subTest(wrong=wrong), self.assertRaises(ValidationError):
                LLMConfig(preset=wrong)

    def test_workflow_cache_key_changes_when_unpinned_preset_updates(self) -> None:
        from yamelias.cli.workflow_runner import _cache_key
        from yamelias.core.registry import BUILTIN_STEPS
        from yamelias.core.workflow import validate_workflow_dict

        wf = validate_workflow_dict(
            {
                "name": "preset_cache",
                "jobs": {
                    "tune": {
                        "step": "llm",
                        "inputs": {"data": "corpus.csv"},
                        "with": {"preset": "starter"},
                    }
                },
            }
        )
        job = wf.jobs["tune"]
        spec = BUILTIN_STEPS["llm"]
        old_key = _cache_key(job, spec, {"data": "abc"}, wf=wf, device_class="cpu")
        newer = LLMPreset("starter", "2030-01", "x", {"epochs": 9.0})
        with mock.patch.object(llm_presets, "LLM_PRESETS", (*LLM_PRESETS, newer)):
            new_key = _cache_key(job, spec, {"data": "abc"}, wf=wf, device_class="cpu")
        self.assertNotEqual(old_key, new_key)


class TestUpdateRules(unittest.TestCase):
    def test_wrong_combinations_are_refused(self) -> None:
        for wrong, message in (
            ({"mode": "causal_qlora", "update": {"method": "full"}}, "4-bit"),
            ({"mode": "causal_qlora", "update": {"method": "freeze"}}, "4-bit"),
            ({"mode": "causal_qlora", "update": {"method": "oft"}}, "4-bit"),
            ({"mode": "causal_qlora", "update": {"lora_variant": "pissa"}}, "4-bit"),
            ({"update": {"method": "full", "lora_variant": "dora"}}, "lora_variant needs"),
            ({"update": {"method": "lora"}, "lora": {"enabled": False}}, "contradicts"),
            ({"update": {"method": "full", "oft_r": 4}}, "oft_r needs"),
            ({"update": {"method": "lora", "trainable_modules": ["score"]}}, "trainable_modules needs"),
            ({"update": {"method": "lora", "target_modules": ["q_proj"]}}, "llm.lora.target_modules"),
            ({"update": {"method": "oft", "oft_r": 4, "oft_block_size": 8}}, "not both"),
            ({"mode": "causal_lora", "update": {"method": "freeze", "unfreeze_last_n_layers": 0}}, "train nothing"),
            ({"update": {"method": "magic"}}, "method"),
            ({"update": {"metod": "full"}}, "metod"),
        ):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValidationError, message):
                LLMConfig(**wrong)

    def test_causal_models_accept_every_method(self) -> None:
        for mode in ("encoder_classification", "causal_lora"):
            for method in ("full", "freeze", "lora", "oft"):
                with self.subTest(mode=mode, method=method):
                    config = LLMConfig(mode=mode, update={"method": method}, lora={"r": 4})
                    self.assertEqual((config.update_method, config.lora.enabled), (method, method == "lora"))
                    self.assertEqual(reload(config), config)
        for variant in ("standard", "dora", "rslora"):
            self.assertEqual(LLMConfig(mode="causal_qlora", update={"lora_variant": variant}).lora_variant, variant)

    def test_the_settings_object_of_the_user_is_not_changed(self) -> None:
        lora = LLMLoRAConfig()
        self.assertFalse(LLMConfig(lora=lora, update=LLMUpdateConfig(method="full")).lora.enabled)
        self.assertTrue(lora.enabled)

    def test_an_old_peft_is_explained(self) -> None:
        def old_config(r=8, target_modules=None):
            """OFT before peft 0.14."""

        for peft in (types.SimpleNamespace(__version__="0.9"), types.SimpleNamespace(OFTConfig=old_config)):
            with self.assertRaises(StepExecutionError) as caught:
                oft_config_class(peft)
            self.assertEqual(caught.exception.code, "YAM-RUN-007")


class TestSwitches(unittest.TestCase):
    def arguments(self, names: str, **settings) -> dict:
        """Build the training arguments with a stand-in for transformers that knows ``names``."""
        kind = inspect.Parameter.KEYWORD_ONLY
        known = inspect.Signature([inspect.Parameter(name, kind) for name in names.split()])
        seen: dict = {}

        class TrainingArguments:
            def __init__(self, **kwargs) -> None:
                seen.update(kwargs)

        TrainingArguments.__init__.__signature__ = known
        _build_training_args(
            types.SimpleNamespace(TrainingArguments=TrainingArguments), output_dir=Path("x"), config=LLMConfig(**settings),
            runtime=RuntimeConfig(), use_fp16=False, use_bf16=False, device="cpu", num_train_examples=8,
        )  # fmt: skip
        return seen

    def test_only_the_switches_that_are_used_reach_the_library(self) -> None:
        before = {
            "output_dir", "num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate",
            "weight_decay", "logging_strategy", "save_strategy", "fp16", "bf16", "use_cpu", "dataloader_num_workers", "seed",
            "report_to", "warmup_steps",
        }  # fmt: skip
        self.assertEqual(set(self.arguments("warmup_steps")), before)
        used = self.arguments(
            "warmup_steps", optimizer="adafactor", lr_scheduler="cosine", neftune_noise_alpha=5, label_smoothing=0.1,
            gradient_checkpointing=True, use_liger_kernel=True, torch_compile=True,
        )  # fmt: skip
        expected = {
            "optim": "adafactor", "lr_scheduler_type": "cosine", "neftune_noise_alpha": 5.0, "label_smoothing_factor": 0.1,
            "gradient_checkpointing": True, "use_liger_kernel": True, "torch_compile": True,
        }  # fmt: skip
        self.assertEqual({name: used[name] for name in expected}, expected)

    def test_early_stopping_works_with_the_old_and_new_names(self) -> None:
        for name in ("eval_strategy", "evaluation_strategy"):
            with self.subTest(name):
                used = self.arguments(f"warmup_steps {name}", early_stopping={"enabled": True})
                self.assertEqual((used[name], used["save_strategy"]), ("epoch", "epoch"))
                self.assertEqual(len({"eval_strategy", "evaluation_strategy"} & set(used)), 1)
                self.assertTrue(used["load_best_model_at_end"])
                self.assertEqual((used["metric_for_best_model"], used["greater_is_better"]), ("eval_loss", False))

    def test_wrong_values_are_refused(self) -> None:
        for wrong in (
            {"optimizer": "adam"}, {"lr_scheduler": "zigzag"}, {"neftune_noise_alpha": 0}, {"neftune_noise_alpha": 51},
            {"label_smoothing": 1.0}, {"label_smoothing": -0.1}, {"early_stopping": {"patience": 0}},
            {"early_stopping": {"threshold": -1}}, {"early_stopping": {"val_size": 1}}, {"early_stopping": {"wait": 1}},
        ):  # fmt: skip
            with self.subTest(wrong=wrong), self.assertRaises(ValidationError):
                LLMConfig(**wrong)

    def test_a_missing_library_says_what_to_install(self) -> None:
        cases = (
            ({"use_liger_kernel": True}, "liger-kernel"),
            ({"optimizer": "adamw_bnb_8bit"}, "bitsandbytes"),
            ({"optimizer": "paged_adamw_8bit"}, "bitsandbytes"),
            ({"torch_compile": True}, "triton"),
        )
        for settings, package in cases:
            with self.subTest(settings=settings), mock.patch("yamelias.llm.common.find_spec", return_value=None):
                with self.assertRaises(StepExecutionError) as caught:
                    check_switch_libraries(LLMConfig(**settings), "cuda")
                self.assertEqual(caught.exception.code, "YAM-RUN-007")
                self.assertIn(f"pip install {package}", caught.exception.hint)
        with mock.patch("yamelias.llm.common.find_spec"):
            for settings, _package in cases:
                check_switch_libraries(LLMConfig(**settings), "cuda")
            with self.assertRaisesRegex(StepExecutionError, "GPU"):
                check_switch_libraries(LLMConfig(use_liger_kernel=True), "cpu")
        with mock.patch("yamelias.llm.common.shutil.which", return_value=None):
            check_switch_libraries(LLMConfig(), "cpu")
            with self.assertRaisesRegex(StepExecutionError, "YAM-RUN-007.*compiler"):
                check_switch_libraries(LLMConfig(torch_compile=True), "cpu")

    def test_validation_rows_are_apart_and_keep_every_label(self) -> None:
        texts = [f"text {i}" for i in range(20)] + ["Same  text", "same text", "only one"]
        labels = ["a"] * 10 + ["b"] * 12 + ["c"]
        config = LLMConfig(early_stopping={"enabled": True, "val_size": 0.3})
        for seed in range(20):
            fit, val = validation_rows(texts, config, seed, labels)
            self.assertEqual(sorted(fit + val), list(range(23)))
            self.assertEqual({labels[i] for i in fit}, {"a", "b", "c"})
            self.assertEqual({labels[i] for i in val}, {"a", "b"})
            self.assertEqual(20 in val, 21 in val)
        self.assertEqual(validation_rows(texts, config, 3, labels), validation_rows(texts, config, 3, labels))
        self.assertEqual(validation_rows(texts, LLMConfig(), 0), (list(range(23)), []))
        self.assertEqual(len(validation_rows(["x", "y"], config, 0)[1]), 1)
        with self.assertRaises(DataError):
            validation_rows(["x", "X "], config, 0)

    def test_validation_rows_of_a_temporal_split_are_the_newest(self) -> None:
        config = LLMConfig(early_stopping={"enabled": True, "val_size": 0.2})

        def split(days: list[int], texts: list[str] | None = None, labels: str = "") -> tuple[list[int], list[int]]:
            dates = pd.Series(pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(days, unit="D"))
            texts = texts or [f"text {i}" for i in range(len(days))]
            return validation_rows(texts, config, 0, list(labels or "ab" * (len(days) // 2)), dates)

        newest_first = list(range(9, -1, -1))
        self.assertEqual(split(newest_first), (list(range(2, 10)), [0, 1]))
        # Rows of one date stay together: the cut moves to the closest change of date.
        self.assertEqual(split([0, 0, 0, 1, 1, 1, 2, 2, 2, 2]), (list(range(6)), [6, 7, 8, 9]))
        self.assertEqual(split([0, 0, 0, 0, 0, 1, 1, 1, 1, 2]), (list(range(9)), [9]))
        # A text that is repeated across the wanted cut moves it.
        texts = [f"text {i}" for i in range(10)]
        self.assertEqual(split(list(range(10)), [*texts[:8], "Text  7", "new"]), (list(range(9)), [9]))
        # The older rows keep two labels.
        self.assertEqual(split(list(range(10)), labels="aaaaaaaaba"), (list(range(9)), [9]))
        impossible = (
            {"days": [3] * 10},
            {"days": list(range(10)), "labels": "aaaaaaaaab"},
            {"days": list(range(10)), "texts": ["same", *texts[1:9], "SAME"]},
        )
        for case in impossible:
            with self.subTest(case=case), self.assertRaises(DataError) as caught:
                split(**case)
            self.assertEqual(caught.exception.code, "YAM-DAT-005")
        dates = pd.Series(pd.date_range("2024-01-01", periods=10))
        self.assertEqual(validation_rows(texts, LLMConfig(), 0, None, dates), (list(range(10)), []))


class TestCommands(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(contextlib.chdir(folder.name))
        news().to_csv("data.csv", index=False)

    def llm(self, *options: str, flags: tuple[str, ...] = ("--check",), code: int = 0) -> dict:
        sets = [part for option in ("runtime.device=cpu", *options) for part in ("--set", option)]
        result = CliRunner().invoke(llm_cli, ["--input", "data.csv", *sets, *flags, "--json"])
        self.assertEqual(result.exit_code, code, result.output)
        return json.loads(result.stdout)

    def test_check_shows_the_plan(self) -> None:
        with mock.patch("yamelias.llm.pipeline._check_model"):
            result = self.llm("preset=max_quality", "epochs=2", "batch_size=4")
            self.assertEqual((result["preset"], result["preset_version"]), ("max_quality", "2026-12"))
            self.assertEqual((result["update"], result["lora_variant"]), ("lora", "rslora"))
            self.assertEqual(result["preset_overrides"], ["epochs"])
            self.assertEqual((result["train_rows"], result["validation_rows"]), (17, 2))
            self.assertEqual(result["training_steps"], 10)
            self.assertNotIn("preset", self.llm())

    def test_check_finds_missing_libraries_and_wrong_combinations(self) -> None:
        with mock.patch("yamelias.llm.common.find_spec", return_value=None):
            for option in ("use_liger_kernel=true", "optimizer=adamw_bnb_8bit"):
                for flags in (("--check",), ("--output-dir", "out")):
                    with self.subTest(option=option, flags=flags):
                        self.assertEqual(self.llm(option, flags=flags, code=1)["error"]["code"], "YAM-RUN-007")
        error = self.llm("mode=causal_qlora", "update.method=full", code=1)["error"]
        self.assertEqual(error["code"], "YAM-CFG-001")
        self.assertIn("4-bit", error["cause"])

    def test_validate_finds_wrong_combinations(self) -> None:
        for llm, code in (
            ({"preset": "low_vram", "mode": "causal_qlora"}, 0),
            ({"mode": "causal_qlora", "update": {"method": "oft"}}, 1),
            ({"preset": "nope"}, 1),
        ):
            jobs = {"jobs": {"tune": {"step": "llm", "inputs": {"data": "data.csv"}, "with": llm}}}
            for content in ({"llm": {"enabled": True, **llm}}, jobs):
                with self.subTest(content=content):
                    Path("p.yml").write_text(yaml.safe_dump(content), encoding="utf-8")
                    result = CliRunner().invoke(cli, ["validate", "p.yml", "--json"])
                    self.assertEqual(result.exit_code != 0, bool(code), result.output)

    def test_the_step_command_saves_settings_that_repeat_the_run(self) -> None:
        with (
            mock.patch("yamelias.llm.pipeline._check_model"),
            mock.patch("yamelias.llm.pipeline._run_hf_encoder_backend", side_effect=lambda split, *_a, **_k: fake_backend(split=split)),
        ):
            result = self.llm("preset=balanced", "lora.r=4", flags=("--output-dir", "out"))
            self.assertEqual((result["preset"], result["preset_overrides"]), ("balanced", ["lora.r"]))
            first = Path("out/settings.yml").read_text(encoding="utf-8")
            args = ["--input", "data.csv", "--step-config", "out/settings.yml", "--output-dir", "out2"]
            self.assertEqual(CliRunner().invoke(llm_cli, args).exit_code, 0)
        saved = yaml.safe_load(first)["llm"]
        self.assertEqual((saved["preset"], saved["preset_version"], saved["lr_scheduler"]), ("balanced", "2026-12", "cosine"))
        self.assertEqual(first, Path("out2/settings.yml").read_text(encoding="utf-8"))
        meta = json.loads(Path("out/llm_meta.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["preset"], meta["preset_version"], meta["preset_overrides"]), ("balanced", "2026-12", ["lora.r"]))
        self.assertEqual((meta["settings"], meta["update"]["method"]), (saved, "lora"))
        report = Path(result["files"]["report"]).read_text(encoding="utf-8")
        for text in ("Training Setup", "Preset: balanced (2026-12)", "Changed: lora.r", "update.method", "cosine", "early_stopping.enabled"):
            self.assertIn(text, report)

    def test_a_job_records_the_preset_and_every_setting(self) -> None:
        request = {
            "job_id": "tune", "step": "llm", "run_id": "r", "job_dir": "job", "resolved_inputs": {"data": "data.csv"},
            "with_config": {"preset": "starter", "update": {"method": "freeze"}, "__runtime__": {"device": "cpu"}},
        }  # fmt: skip
        with (
            mock.patch("yamelias.llm.pipeline._check_model"),
            mock.patch("yamelias.llm.pipeline._run_hf_encoder_backend", side_effect=lambda split, *_a, **_k: fake_backend(split=split)),
        ):
            result = execute_job_request(request)
        manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
        self.assertEqual((manifest["preset"], manifest["preset_version"]), ("starter", "2026-12"))
        self.assertEqual((manifest["settings"]["epochs"], manifest["settings"]["update"]["method"]), (1.0, "freeze"))
        self.assertEqual(manifest["settings"], yaml.safe_load(Path("job/settings.yml").read_text(encoding="utf-8"))["llm"])

    def test_a_pipeline_records_the_preset_and_every_setting(self) -> None:
        news().to_parquet("corpus.parquet")
        content = {
            "runtime": {"device": "cpu"}, "storage": {"backend": "parquet", "path": "corpus.parquet"},
            "llm": {"enabled": True, "preset": "balanced"},
        }  # fmt: skip
        Path("p.yml").write_text(yaml.safe_dump(content), encoding="utf-8")
        run = run_pipeline("p.yml", only_stage="llm", llm_backend_fn=fake_backend)
        saved = Path(run["manifest"]).read_text(encoding="utf-8")
        self.assertIn('"preset_version": "2026-12"', saved)
        self.assertIn('"lr_scheduler": "cosine"', saved)


def save_tiny_models(root: Path) -> None:
    """Save a BERT and a Llama so small that they train in a moment, which read letter by letter."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
    )

    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokens = Tokenizer(models.BPE({letter: i for i, letter in enumerate([*letters, "[PAD]", "[EOS]"])}, []))
    tokens.pre_tokenizer, tokens.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens, eos_token="[EOS]", pad_token="[PAD]")
    pad, eos = len(letters), len(letters) + 1
    size = {"vocab_size": eos + 1, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2}
    torch.manual_seed(0)
    BertForSequenceClassification(BertConfig(**size, max_position_embeddings=128, pad_token_id=pad)).save_pretrained(root / "bert")
    LlamaForCausalLM(
        LlamaConfig(**size, max_position_embeddings=512, pad_token_id=pad, eos_token_id=eos, bos_token_id=eos, tie_word_embeddings=False)
    ).save_pretrained(root / "llama")
    for name in ("bert", "llama"):
        tokenizer.save_pretrained(root / name)


@unittest.skipUnless(HAS_LIBRARIES, "Needs yamelias[llm]")
class TestRealTraining(unittest.TestCase):
    """Train tiny models for real: what is trained, saved and loaded again."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        save_tiny_models(cls.root)

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def config(self, model: str, **settings) -> LLMConfig:
        base = {
            "enabled": True, "base_model": str(self.root / model), "title_column": None, "epochs": 1, "batch_size": 4,
            "learning_rate": 0.01, "max_length": 400, "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
            "mode": "encoder_classification" if model == "bert" else "causal_lora", "prompt": {"max_new_tokens": 2},
        }  # fmt: skip
        return LLMConfig(**{**base, **settings})

    def train(self, model: str, device: str = "cpu", frame: pd.DataFrame | None = None, **settings):
        """Train. Return the result, the model from before and the one that was trained."""
        import transformers

        kept: list = []
        real_init = transformers.Trainer.__init__

        def init(trainer, *args, **kwargs):
            trained = kwargs["model"]
            before = {name: param.detach().clone().cpu() for name, param in trained.named_parameters()}
            kept.append(types.SimpleNamespace(trainer=trainer, model=trained, before=before, options=kwargs))
            real_init(trainer, *args, **kwargs)

        with mock.patch.object(transformers.Trainer, "__init__", init):
            result = run_llm_finetuning(
                news() if frame is None else frame,
                self.config(model, **settings),
                RuntimeConfig(device=device, random_state=1),
                output_dir=self.out,
            )
        return result, kept[0]

    def changed(self, run) -> set[str]:
        """Name the weights that the training really changed, and check that they are the trainable ones."""
        after = {name: param.detach().cpu() for name, param in run.model.named_parameters()}
        changed = {name for name in after if not after[name].float().equal(run.before[name].float())}
        trainable = {name for name, param in run.model.named_parameters() if param.requires_grad}
        self.assertLessEqual(changed, trainable)
        return changed

    def logits(self, model):
        import torch

        ids = torch.tensor([[11, 5, 6, 7], [12, 8, 9, 10]])
        with torch.no_grad():
            return model.eval().cpu().float()(input_ids=ids, attention_mask=torch.ones_like(ids)).logits

    def check_saved(self, kind: str, run) -> None:
        """The saved model must answer like the one in memory."""
        import torch
        import transformers
        from peft import PeftModel

        encoder = kind == "bert"
        loader = transformers.AutoModelForSequenceClassification if encoder else transformers.AutoModelForCausalLM
        folder = self.out / "adapter"
        if (folder / "adapter_config.json").exists():
            loaded = PeftModel.from_pretrained(loader.from_pretrained(self.root / kind), folder)
        else:
            loaded = loader.from_pretrained(folder)
        difference = (self.logits(loaded) - self.logits(run.model)).abs().max().item()
        self.assertLess(difference, 1e-3)
        self.assertTrue(torch.isfinite(self.logits(loaded)).all())
        self.assertEqual([path.name for path in self.out.iterdir() if path.name.startswith("_")], [])

    def test_each_method_trains_and_saves_the_right_weights(self) -> None:
        methods = {
            "full": {"method": "full"}, "freeze": {"method": "freeze", "unfreeze_last_n_layers": 1},
            "standard": {"method": "lora"}, "dora": {"lora_variant": "dora"}, "rslora": {"lora_variant": "rslora"},
            "pissa": {"lora_variant": "pissa"}, "oft": {"method": "oft", "oft_block_size": 4},
            "oft_r": {"method": "oft", "oft_r": 4, "oft_eps": 0.001, "target_modules": ["query", "q_proj"]},
        }  # fmt: skip
        for kind in ("bert", "llama"):
            for name, update in methods.items():
                with self.subTest(kind=kind, name=name):
                    result, run = self.train(kind, update=update)
                    changed, trained = self.changed(run), result.metrics["trainable_params"]
                    self.assertTrue(changed)
                    if name == "full":
                        self.assertEqual(trained, result.metrics["total_params"])
                        self.assertFalse(hasattr(run.model, "peft_config"))
                    elif name == "freeze":
                        expected = ("bert.encoder.layer.2.", "classifier.") if kind == "bert" else ("model.layers.2.",)
                        inside = {n for n in run.before if n.startswith(expected)}
                        self.assertEqual({n.split(".")[0] for n in changed}, {n.split(".")[0] for n in inside})
                        self.assertLessEqual(changed, inside)
                        self.assertEqual(trained, sum(run.before[n].numel() for n in inside))
                    else:
                        mark = "oft_" if update.get("method") == "oft" else "lora_"
                        self.assertTrue(all(mark in n or "classifier" in n for n in changed), changed)
                        self.assertTrue(any(mark in n for n in changed))
                        self.assertLess(trained, result.metrics["total_params"])
                    settings = run.model.peft_config["default"] if hasattr(run.model, "peft_config") else None
                    if name in ("standard", "dora", "rslora", "pissa"):
                        used = (settings.use_dora, settings.use_rslora, settings.init_lora_weights)
                        self.assertEqual(used, (name == "dora", name == "rslora", "pissa" if name == "pissa" else True))
                    if name == "oft_r":
                        self.assertEqual((settings.r, settings.coft, settings.eps), (4, True, 0.001))
                    self.check_saved(kind, run)

    def test_dora_trains_more_weights_than_lora_and_smaller_blocks_fewer(self) -> None:
        def size(**update) -> int:
            return self.train("llama", update=update)[0].metrics["trainable_params"]

        self.assertGreater(size(lora_variant="dora"), size())
        self.assertEqual(size(lora_variant="rslora"), size(lora_variant="pissa"))
        self.assertLess(size(method="oft", oft_block_size=2), size(method="oft", oft_block_size=8))

    def test_freeze_can_train_only_the_modules_that_are_named(self) -> None:
        _result, run = self.train("bert", update={"method": "freeze", "unfreeze_last_n_layers": 0})
        self.assertEqual(self.changed(run), {"classifier.weight", "classifier.bias"})
        update = {"method": "freeze", "unfreeze_last_n_layers": 0, "trainable_modules": ["lm_head"]}
        _result, run = self.train("llama", update=update)
        self.assertEqual(self.changed(run), {"lm_head.weight"})
        for modules, message in ((["nope"], "no module 'nope'"), (["act_fn"], "no weights to train")):
            with self.subTest(modules=modules), self.assertRaisesRegex(StepExecutionError, message):
                self.train("llama", update={**update, "trainable_modules": modules})

    def test_freeze_reaches_tied_weights(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        model = LlamaForCausalLM(LlamaConfig(vocab_size=9, hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1, tie_word_embeddings=True, pad_token_id=0))
        config = self.config("llama", update={"method": "freeze", "unfreeze_last_n_layers": 0, "trainable_modules": ["lm_head"]})
        _freeze_all_but(model, config, torch)
        self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad], ["model.embed_tokens.weight"])

    def test_the_switches_reach_the_training(self) -> None:
        optimizers = ("sgd", "adafactor") + (("adamw_bnb_8bit", "paged_adamw_8bit") if find_spec("bitsandbytes") else ())
        cases = [{"optimizer": name} for name in optimizers]
        cases += [{"lr_scheduler": name} for name in ("cosine", "constant", "constant_with_warmup", "polynomial")]
        cases += [
            {"neftune_noise_alpha": 5.0}, {"label_smoothing": 0.1}, {"gradient_checkpointing": True},
            {"gradient_checkpointing": True, "update": {"method": "freeze", "unfreeze_last_n_layers": 1}},
        ]  # fmt: skip
        names = {"optimizer": "optim", "lr_scheduler": "lr_scheduler_type", "label_smoothing": "label_smoothing_factor"}
        for kind in ("bert", "llama"):
            _result, plain = self.train(kind)
            for switches in cases:
                with self.subTest(kind=kind, switches=switches):
                    result, run = self.train(kind, **switches)
                    self.assertTrue(self.changed(run))
                    for name in set(switches) - {"update"}:
                        self.assertEqual(getattr(run.trainer.args, names.get(name, name)), switches[name])
                    if "gradient_checkpointing" not in switches:  # the same weights, trained another way
                        weights, others = (dict(r.model.named_parameters()) for r in (run, plain))
                        self.assertTrue(any(not weights[n].equal(others[n]) for n in weights if weights[n].requires_grad))
                    self.assertTrue(result.epoch_history)

    def test_a_compiled_model_is_trained_and_saved(self) -> None:
        """With the ``eager`` backend, which needs no compiler: the default one is not available everywhere."""

        def switches(config, params):
            return _switch_args(config, params) | {"torch_compile_backend": "eager"}

        for kind in ("bert", "llama"):
            with (
                self.subTest(kind=kind),
                mock.patch("yamelias.llm.common._switch_args", switches),
                mock.patch("yamelias.llm.pipeline.check_switch_libraries"),
            ):
                _result, run = self.train(kind, torch_compile=True)
                self.assertTrue(run.trainer.args.torch_compile)
                self.assertTrue(self.changed(run))
                self.check_saved(kind, run)

    def test_early_stopping_never_sees_the_test_rows_and_keeps_the_best_epoch(self) -> None:
        settings = {
            "epochs": 12, "learning_rate": 0.3, "early_stopping": {"enabled": True, "patience": 3, "threshold": 100, "val_size": 0.2},
        }  # fmt: skip
        got_worse = []
        plan = plan_llm(news(), self.config("bert", **settings), RuntimeConfig(random_state=1, device="cpu"), check_libraries=False)
        test_rows = {int(text.split()[0].removeprefix("n")) for text in plan.split.x_test}
        self.assertTrue(test_rows)
        for kind in ("bert", "llama"):
            for update in ({"method": "full"}, {"lora_variant": "pissa"}, {"method": "lora"}):
                with self.subTest(kind=kind, update=update):
                    result, run = self.train(kind, update=update, **settings)
                    sides = [self.rows_seen(run.options[name]) for name in ("train_dataset", "eval_dataset")]
                    self.assertFalse(sides[0] & sides[1])
                    self.assertFalse((sides[0] | sides[1]) & test_rows)
                    self.assertEqual(len(sides[1]), result.metrics["validation_samples"])
                    self.assertEqual(len(sides[0] | sides[1]), result.metrics["train_samples"])
                    self.assertEqual(result.metrics["train_samples"] + result.metrics["test_samples"], 24)
                    losses = [row["eval_loss"] for row in result.epoch_history if row["eval_loss"] is not None]
                    self.assertEqual(len(losses), 4)  # the first one, and three that did not improve enough
                    got_worse.append(losses[-1] > min(losses))
                    self.assertAlmostEqual(run.trainer.evaluate()["eval_loss"], min(losses), places=3)
                    self.check_saved(kind, run)
        self.assertTrue(any(got_worse))  # otherwise, the best epoch was always the last one

    def test_early_stopping_validates_with_the_newest_rows_of_a_temporal_split(self) -> None:
        settings = {"early_stopping": {"enabled": True, "val_size": 0.2}, "split": {"strategy": "temporal"}}
        for name, rows_a_day in (("daily", 1), ("tied", 4)):
            frame = news()
            days = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(frame.index // rows_a_day, unit="D"))
            frame = frame.assign(published_at=days.dt.strftime("%Y-%m-%d")).sample(frac=1, random_state=3)
            for kind in ("bert", "llama"):
                with self.subTest(name=name, kind=kind):
                    plan = plan_llm(frame, self.config(kind, **settings), RuntimeConfig(random_state=1, device="cpu"))
                    result, run = self.train(kind, frame=frame, **settings)
                    fit, val = (self.rows_seen(run.options[side]) for side in ("train_dataset", "eval_dataset"))
                    test = {int(text.split()[0].removeprefix("n")) for text in plan.split.x_test}
                    self.assertTrue(fit and val and test)
                    self.assertLess(days[list(fit)].max(), days[list(val)].min())
                    self.assertLess(days[list(val)].max(), days[list(test)].min())
                    self.assertFalse(fit & val or (fit | val) & test)
                    self.assertEqual({row % 2 for row in fit}, {0, 1})  # ``news`` takes turns with the labels
                    self.assertEqual(len(run.options["train_dataset"]) + len(val), len(plan.split.x_train))
                    self.assertEqual({len(val), plan.validation_samples}, {result.metrics["validation_samples"]})

    def save_wide_models(self) -> None:
        """Save models with the shapes that matter for PiSSA: 32 wide, Qwen2.5-0.5B's attention, and GPT-2's layers."""
        import transformers

        tokenizer = transformers.AutoTokenizer.from_pretrained(self.root / "llama")
        size = {"vocab_size": len(tokenizer), "pad_token_id": tokenizer.pad_token_id}
        small = size | {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2}
        qwen = size | {
            "hidden_size": 896, "intermediate_size": 256, "num_hidden_layers": 1, "num_attention_heads": 14, "num_key_value_heads": 2,
        }  # fmt: skip
        for name, model in {
            "bert32": transformers.BertForSequenceClassification(transformers.BertConfig(**small, max_position_embeddings=128)),
            "llama32": transformers.LlamaForCausalLM(transformers.LlamaConfig(**small)),
            "qwen": transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**qwen)),
            "gpt2": transformers.GPT2LMHeadModel(transformers.GPT2Config(**size, n_embd=32, n_layer=1, n_head=2)),
        }.items():
            model.save_pretrained(self.root / name)
            tokenizer.save_pretrained(self.root / name)

    def test_a_pissa_rank_above_the_size_of_a_layer_is_refused_before_training(self) -> None:
        import transformers

        self.save_wide_models()
        update, runtime = {"lora_variant": "pissa"}, RuntimeConfig(device="cpu")
        for name, rank, limit, layer in (
            ("bert32", 64, 32, "query"), ("llama32", 64, 32, "q_proj"), ("qwen", 129, 128, "k_proj"), ("gpt2", 33, 32, "c_attn"),
        ):  # fmt: skip
            mode = "encoder_classification" if name == "bert32" else "causal_lora"
            for targets in ([], [layer]):
                config = self.config(name, mode=mode, update=update, lora={"r": rank, "target_modules": targets})
                attempts = {
                    "check": (lambda c: plan_llm(news(), c, runtime), contextlib.nullcontext()),
                    # As when the check cannot build the model.
                    "training": (
                        lambda c: run_llm_finetuning(news(), c, runtime, output_dir=self.out),
                        mock.patch("yamelias.llm.pipeline._check_model"),
                    ),
                }
                for attempt, (start, setup) in attempts.items():
                    with self.subTest(name=name, targets=targets, attempt=attempt), setup:
                        with mock.patch.object(transformers.Trainer, "train") as trained:
                            with self.assertRaises(StepExecutionError) as caught:
                                start(config)
                        trained.assert_not_called()
                        self.assertEqual((caught.exception.code, caught.exception.origin), ("YAM-RUN-025", "llm.lora.r"))
                        self.assertIn(f"valid lora.r is {limit}.", caught.exception.cause)
                        self.assertIn(layer, caught.exception.cause)
                        self.assertIn("llm.lora.target_modules", caught.exception.hint)
                        self.assertFalse((self.out / "_pissa_start").exists())
                # The biggest rank that fits is accepted, and so is any other variant.
                for fits in ({"lora": {"r": limit, "target_modules": targets}}, {"update": {"lora_variant": "rslora"}}):
                    plan_llm(news(), LLMConfig(**{**config.model_dump(), **fits}), runtime)

    def test_the_biggest_pissa_rank_that_fits_is_trained_and_saved(self) -> None:
        self.save_wide_models()
        for name, rank, targets in (("bert32", 32, []), ("llama32", 32, []), ("qwen", 128, ["k_proj"]), ("qwen", 200, ["o_proj"])):
            with self.subTest(name=name, rank=rank):
                mode = "encoder_classification" if name == "bert32" else "causal_lora"
                lora = {"r": rank, "target_modules": targets, "dropout": 0.0}
                _result, run = self.train(name, mode=mode, update={"lora_variant": "pissa"}, lora=lora, learning_rate=1e-4)
                self.assertTrue((self.out / "adapter" / "adapter_model.safetensors").is_file())
                self.assertFalse((self.out / "_pissa_start").exists())

    def test_a_failed_pissa_run_leaves_no_temporary_folder(self) -> None:
        for broken in ("yamelias.llm.common._save_pissa_as_lora", "transformers.Trainer.train"):
            for kind in ("bert", "llama"):
                with self.subTest(broken=broken, kind=kind), mock.patch(broken, side_effect=RuntimeError("broken")) as failed:
                    with self.assertRaisesRegex(RuntimeError, "broken"):
                        self.train(kind, update={"lora_variant": "pissa"})
                    failed.assert_called_once()
                    self.assertFalse((self.out / "_pissa_start").exists())

    def rows_seen(self, dataset) -> set[int]:
        """Say which rows of ``news`` a dataset holds, from the word that names each one."""
        from tokenizers import pre_tokenizers

        letters = dict(enumerate(sorted(pre_tokenizers.ByteLevel.alphabet())))
        texts = ["".join(letters.get(int(token), "") for token in item["input_ids"]).replace("\u0120", " ") for item in dataset]
        return {int(re.search(r"n(\d+) (?:study|miracle)", text).group(1)) for text in texts}

    def test_instruction_sft_with_every_kind_of_update(self) -> None:
        import transformers

        frame = pd.DataFrame({"q": [f"n{i} study" for i in range(20)], "a": ["real"] * 20})
        prompts = [{"prompt": "n1 study", "expected_keywords": ["real"]}]
        for update in ({"method": "full"}, {"lora_variant": "pissa"}, {"method": "oft", "oft_block_size": 4}):
            with self.subTest(update=update):
                config = self.config(
                    "llama", task="instruction_sft", content_column="q", target_column="a", update=update, epochs=12,
                    early_stopping={"enabled": True, "patience": 2},
                    prompt_benchmark={"enabled": True, "max_new_tokens": 16, "prompts": prompts},
                )  # fmt: skip
                result = run_llm_finetuning(frame, config, RuntimeConfig(device="cpu"), output_dir=self.out)
                self.assertIsNotNone(result.metrics["eval_loss"])
                self.assertGreater(result.metrics["validation_samples"], 0)
                # "base" must be the original model, although some updates replace its weights.
                answers = result.prompt_benchmark.comparison_df.iloc[0]
                self.assertNotEqual(answers["base_output"], answers["tuned_output"])
                base = LLMConfig(**{**config.model_dump(), "update": {"method": "lora"}, "lora": {}, "learning_rate": 1e-12})
                transformers.set_seed(0)
                again = run_llm_finetuning(frame, base, RuntimeConfig(device="cpu"), output_dir=self.out)
                self.assertEqual(answers["base_output"], again.prompt_benchmark.comparison_df.iloc[0]["base_output"])

    def test_the_check_accepts_what_the_installed_libraries_can_do(self) -> None:
        for update in ({"method": "oft"}, {"method": "full"}, {"lora_variant": "dora"}):
            plan = types.SimpleNamespace(device="cpu", hf_token=None, train_pairs=[])
            _check_model(plan, self.config("llama", update=update))

    @unittest.skipUnless(HAS_LIBRARIES and __import__("torch").cuda.is_available(), "Needs a GPU")
    def test_half_precision_on_a_gpu(self) -> None:
        """In fp16, the original weights can only be trained in 32 bits. 4-bit models accept DoRA and rsLoRA."""
        import torch

        for precision, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            for update in ({"method": "full"}, {"method": "freeze", "unfreeze_last_n_layers": 1}, {"method": "oft", "oft_block_size": 4}, {"lora_variant": "pissa"}):
                with self.subTest(precision=precision, update=update):
                    _result, run = self.train("llama", device="cuda", precision=precision, update=update)
                    self.assertTrue(self.changed(run))
                    if update.get("method") in ("full", "freeze"):
                        self.assertEqual({p.dtype for p in run.model.parameters()}, {dtype})
        if find_spec("bitsandbytes"):
            for variant in ("standard", "dora", "rslora"):
                with self.subTest(variant=variant):
                    _result, run = self.train("llama", device="cuda", mode="causal_qlora", update={"lora_variant": variant})
                    self.assertTrue(self.changed(run))


if __name__ == "__main__":
    unittest.main()
