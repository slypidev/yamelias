import datetime as dt
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from yamelias.classification.pipeline import run_classification
from yamelias.core.config import (
    ClassificationConfig,
    CVConfig,
    ModelSpecConfig,
    RuntimeConfig,
    SearchConfig,
    SplitConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import ConfigError, DataError
from yamelias.core.splitting import split_train_test_temporal


def _dated_corpus() -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
    for idx, ts in enumerate(dates):
        is_real = idx % 2 == 0
        rows.append(
            {
                "title": f"{'Clinic' if is_real else 'Hoax'} story {idx}",
                "content": (
                    f"hospital vaccine clinical study data verified day {idx}"
                    if is_real
                    else f"secret alien miracle hoax conspiracy viral claim day {idx}"
                ),
                "label": "real" if is_real else "fake",
                "source_dataset": f"src_{idx % 3}",
                "published_at": ts.isoformat(),
            }
        )
    return pd.DataFrame(rows)


class TestTemporalSplittingAndTimeAwareCV(unittest.TestCase):
    def test_strict_less_than_cutoff_prevents_boundary_leakage(self):
        df = _dated_corpus()
        # Unquoted YAML date (parsed by PyYAML as datetime.date) coerces cleanly
        split_cfg_from_date = SplitConfig.model_validate(
            {"strategy": "temporal", "cutoff_date": dt.date(2024, 1, 21)}
        )
        self.assertEqual(split_cfg_from_date.cutoff_date, "2024-01-21")

        # Give two rows the exact cutoff timestamp: both MUST land in test, never train.
        cutoff = "2024-01-21T00:00:00+00:00"
        df.loc[19, "published_at"] = cutoff
        df.loc[20, "published_at"] = cutoff

        split = split_train_test_temporal(
            df,
            title_column="title",
            content_column="content",
            label_column="label",
            date_column="published_at",
            cutoff_date=cutoff,
            balance_scope="train_only",
            max_elements=100,
        )
        assert split.train_dates is not None and split.test_dates is not None
        cutoff_ts = pd.Timestamp(cutoff)
        self.assertTrue((split.train_dates < cutoff_ts).all())
        self.assertTrue((split.test_dates >= cutoff_ts).all())
        self.assertLess(split.train_dates.max(), split.test_dates.min())
        # Train dates remain chronologically non-decreasing after train_only balancing
        self.assertTrue(split.train_dates.is_monotonic_increasing)

    def test_auto_cutoff_from_test_size_and_missing_date_policies(self):
        df = _dated_corpus()
        df.loc[0, "published_at"] = "not-a-date"

        with self.assertRaises(DataError) as err_ctx:
            split_train_test_temporal(
                df,
                title_column="title",
                content_column="content",
                label_column="label",
                missing_date_policy="error",
            )
        self.assertEqual(err_ctx.exception.code, "YAM-DAT-006")

        split = split_train_test_temporal(
            df,
            title_column="title",
            content_column="content",
            label_column="label",
            test_size=0.25,
            missing_date_policy="drop",
            max_elements=100,
        )
        assert split.train_dates is not None and split.test_dates is not None
        self.assertLess(split.train_dates.max(), split.test_dates.min())

    def test_missing_date_column_and_invalid_cutoff_raise_structured_errors(self):
        df = _dated_corpus().drop(columns=["published_at"])
        with self.assertRaises(DataError) as ctx:
            split_train_test_temporal(
                df,
                title_column="title",
                content_column="content",
                label_column="label",
            )
        self.assertEqual(ctx.exception.code, "YAM-DAT-006")

        with self.assertRaises(ConfigError) as cfg_ctx:
            split_train_test_temporal(
                _dated_corpus(),
                title_column="title",
                content_column="content",
                label_column="label",
                cutoff_date="definitely-invalid-date",
            )
        self.assertEqual(cfg_ctx.exception.code, "YAM-CFG-010")

    def test_time_series_split_requires_temporal_strategy_and_runs_end_to_end(self):
        with self.assertRaises(ValidationError):
            ClassificationConfig(
                enabled=True,
                split=SplitConfig(strategy="stratified"),
                cv=CVConfig(method="time_series_split", parameters={"n_splits": 3}),
            )

        with self.assertRaises(ValidationError):
            CVConfig(method="time_series_split", parameters={"n_splits": 3, "shuffle": True})

        df = _dated_corpus()
        cfg = ClassificationConfig(
            enabled=True,
            elements=100,
            test_size=0.25,
            split=SplitConfig(strategy="temporal", date_column="published_at"),
            search=SearchConfig(method="grid", parameters={"scoring": "f1_macro"}),
            cv=CVConfig(method="time_series_split", parameters={"n_splits": 3}),
            models={
                "lr": ModelSpecConfig(
                    name="LogReg",
                    **{"class": "LogisticRegression"},
                    parameters={"clf__C": [1.0], "clf__max_iter": [50]},
                )
            },
            vectorizers={
                "TfidfVectorizer": VectorizerSpecConfig(
                    parameters={"TfidfVectorizer__max_features": [40]}
                )
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = run_classification(df, cfg, RuntimeConfig(n_jobs=1, random_state=42), output_dir=Path(tmp))
            self.assertEqual(len(res.results_df), 1)

    def test_repeated_stratified_and_stratified_group_kfold_run_cleanly(self):
        df = _dated_corpus()
        for cv_cfg in (
            CVConfig(method="repeated_stratified_kfold", parameters={"n_splits": 2, "n_repeats": 2}),
            CVConfig(method="stratified_group_kfold", parameters={"n_splits": 2}),
        ):
            cfg = ClassificationConfig(
                enabled=True,
                elements=100,
                test_size=0.25,
                search=SearchConfig(method="grid", parameters={"scoring": "f1_macro"}),
                cv=cv_cfg,
                models={
                    "lr": ModelSpecConfig(
                        name="LogReg",
                        **{"class": "LogisticRegression"},
                        parameters={"clf__C": [1.0], "clf__max_iter": [50]},
                    )
                },
                vectorizers={
                    "TfidfVectorizer": VectorizerSpecConfig(
                        parameters={"TfidfVectorizer__max_features": [40]}
                    )
                },
            )
            with tempfile.TemporaryDirectory() as tmp:
                res = run_classification(df, cfg, RuntimeConfig(n_jobs=1, random_state=42), output_dir=Path(tmp))
                self.assertEqual(len(res.results_df), 1)


if __name__ == "__main__":
    unittest.main()
