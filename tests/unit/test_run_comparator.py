import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.cli.steps import report_cli
from yamelias.core.config import PipelineConfig, RuntimeConfig
from yamelias.core.errors import DataError
from yamelias.core.manifest import write_manifest
from yamelias.report.comparator import compare_runs, diff_configs


def _make_fake_run(
    run_dir: Path,
    *,
    input_hash: str,
    n_jobs: int,
    rows: list[dict],
    plugins: dict[str, str] | None = None,
) -> Path:
    cls_dir = run_dir / "classification"
    cls_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cls_dir / "results.csv", index=False)
    write_manifest(
        run_dir,
        config=PipelineConfig(runtime=RuntimeConfig(n_jobs=n_jobs, random_state=42)),
        input_hash=input_hash,
        plugins=plugins,
    )
    return run_dir


class TestRunComparator(unittest.TestCase):
    def test_diff_configs_redacts_sensitive_keys_and_reports_changes(self):
        diffs = diff_configs(
            {"runtime": {"n_jobs": 1}, "storage": {"password": "secretA"}},
            {"runtime": {"n_jobs": 2}, "storage": {"password": "secretB"}},
        )
        keys = [d["key"] for d in diffs]
        self.assertEqual(keys, ["runtime.n_jobs"])

    def test_compare_runs_computes_metric_deltas_config_diffs_and_cli_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _make_fake_run(
                root / "run_a",
                input_hash="abc123",
                n_jobs=1,
                rows=[
                    {
                        "vectorizer": "TfidfVectorizer",
                        "model_id": "lr",
                        "test_f1_macro": 0.80,
                        "test_accuracy": 0.82,
                        "cv_best_score": 0.79,
                        "fit_seconds": 1.2,
                    }
                ],
                plugins={"preprocessor:norm": "1.0.0"},
            )
            run_b = _make_fake_run(
                root / "run_b",
                input_hash="abc123",
                n_jobs=2,
                rows=[
                    {
                        "vectorizer": "TfidfVectorizer",
                        "model_id": "lr",
                        "test_f1_macro": 0.86,
                        "test_accuracy": 0.88,
                        "cv_best_score": 0.85,
                        "fit_seconds": 0.9,
                    },
                    {
                        "vectorizer": "HashingVectorizer",
                        "model_id": "mnb",
                        "test_f1_macro": 0.77,
                        "test_accuracy": 0.78,
                        "cv_best_score": 0.75,
                        "fit_seconds": 0.3,
                    },
                ],
                plugins={"preprocessor:norm": "1.1.0"},
            )

            res = compare_runs(run_a, run_b, output_dir=root / "cmp_out")
            self.assertTrue(res.same_input_hash)
            self.assertTrue(res.html_path.is_file())
            self.assertTrue(res.json_path.is_file())
            self.assertEqual(len(res.metric_rows), 2)
            lr_row = next(r for r in res.metric_rows if r["model_id"] == "lr")
            self.assertEqual(lr_row["f1_delta"], "+0.0600")
            self.assertEqual(lr_row["status"], "both")
            mnb_row = next(r for r in res.metric_rows if r["model_id"] == "mnb")
            self.assertEqual(mnb_row["status"], "only_b")

            payload = json.loads(res.json_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(payload["best_f1_a"], 0.80)
            self.assertAlmostEqual(payload["best_f1_b"], 0.86)

            # Both `yamelias-report compare` and `yamelias compare-runs` work cleanly
            runner = CliRunner()
            c1 = runner.invoke(
                report_cli,
                ["compare", str(run_a), str(run_b), "--output-dir", str(root / "cli1")],
            )
            self.assertEqual(c1.exit_code, 0, c1.output)
            self.assertIn("same_input_hash=True", c1.output)

            c2 = runner.invoke(
                cli,
                ["compare-runs", str(run_a), str(run_b), "--output-dir", str(root / "cli2")],
            )
            self.assertEqual(c2.exit_code, 0, c2.output)

            # `yamelias-report merge` subcommand also works cleanly
            m1 = runner.invoke(
                report_cli,
                ["merge", str(res.html_path), "--output-dir", str(root / "cli3")],
            )
            self.assertEqual(m1.exit_code, 0, m1.output)

    def test_compare_runs_missing_manifest_raises_structured_data_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "empty_a").mkdir()
            (root / "empty_b").mkdir()
            with self.assertRaises(DataError) as ctx:
                compare_runs(root / "empty_a", root / "empty_b", output_dir=root / "out")
            self.assertEqual(ctx.exception.code, "YAM-DAT-007")


if __name__ == "__main__":
    unittest.main()
