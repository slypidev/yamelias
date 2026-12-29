import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml
from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from yamelias.classification.ensemble import (
    BaseCandidate,
    resolve_ensemble_sets,
    run_ensemble_tournament,
)
from yamelias.classification.predict import predict_texts
from yamelias.cli.runner import run_pipeline
from yamelias.core.config import (
    ClassificationConfig,
    EnsembleConfig,
    ModelSpecConfig,
    RuntimeConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.splitting import split_train_test_leak_free


def _dummy_candidate(
    slug: str,
    model_id: str,
    vectorizer: str,
    cv_score: float,
    test_f1: float,
    estimator=None,
) -> BaseCandidate:
    if estimator is None:
        estimator = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression())])
    return BaseCandidate(
        slug=slug,
        model_id=model_id,
        model_name=model_id.upper(),
        vectorizer=vectorizer,
        cv_best_score=cv_score,
        test_f1_macro=test_f1,
        estimator=estimator,
    )


class TestEnsemblesAndTournamentPhase3(unittest.TestCase):
    def test_config_rejects_duplicate_ids_too_few_members_and_unknown_refs(self):
        # Duplicate in model_ids
        with self.assertRaises(ValidationError):
            EnsembleConfig(enabled=True, model_ids=["mnb", "mnb"])

        # Duplicate in custom_sets
        with self.assertRaises(ValidationError):
            EnsembleConfig(enabled=True, custom_sets={"dup": ["lr", "rf", "lr"]})

        # Fewer than 2 distinct IDs
        with self.assertRaises(ValidationError):
            EnsembleConfig(enabled=True, model_ids=["mnb"])

        # Enabled with no presets/custom/model_ids
        with self.assertRaises(ValidationError):
            EnsembleConfig(enabled=True, presets=[], model_ids=[], custom_sets={})

        # Enabled with no methods
        with self.assertRaises(ValidationError):
            EnsembleConfig(enabled=True, methods=[])

        # Unknown model reference caught at ClassificationConfig validation time
        with self.assertRaises(ValidationError):
            ClassificationConfig(
                enabled=True,
                models={
                    "lr": ModelSpecConfig(name="LR", **{"class": "LogisticRegression"}),
                    "mnb": ModelSpecConfig(name="MNB", **{"class": "MultinomialNB"}),
                },
                vectorizers={"TfidfVectorizer": VectorizerSpecConfig()},
                ensembles=EnsembleConfig(enabled=True, presets=[], model_ids=["lr", "does_not_exist"]),
            )

        # Regression B1: colliding sanitized custom_sets keys rejected before run
        with self.assertRaises(ValidationError):
            EnsembleConfig(
                enabled=True,
                presets=[],
                custom_sets={"my mix": ["lr", "mnb"], "my_mix": ["svc", "rf"]},
            )
        with self.assertRaises(ValidationError):
            EnsembleConfig(
                enabled=True,
                presets=[],
                custom_sets={"!!!": ["lr", "mnb"], "???": ["svc", "rf"]},
            )

        # Regression B2: incompatible_models excluded from valid ensemble references
        with self.assertRaises(ValidationError):
            ClassificationConfig(
                enabled=True,
                models={
                    "lr": ModelSpecConfig(name="LR", **{"class": "LogisticRegression"}),
                    "mnb": ModelSpecConfig(name="MNB", **{"class": "MultinomialNB"}),
                },
                vectorizers={
                    "TfidfVectorizer": VectorizerSpecConfig(incompatible_models=["mnb"]),
                },
                ensembles=EnsembleConfig(enabled=True, presets=[], model_ids=["lr", "mnb"]),
            )
        with self.assertRaises(ValidationError):
            ClassificationConfig(
                enabled=True,
                models={
                    "lr": ModelSpecConfig(name="LR", **{"class": "LogisticRegression"}),
                    "mnb": ModelSpecConfig(name="MNB", **{"class": "MultinomialNB"}),
                },
                vectorizers={
                    "TfidfVectorizer": VectorizerSpecConfig(incompatible_models=["mnb"]),
                    "CountVectorizer": VectorizerSpecConfig(),
                },
                ensembles=EnsembleConfig(enabled=True, presets=[], model_ids=["lr", "TfidfVectorizer_mnb"]),
            )

    def test_presets_rank_strictly_by_cv_score_deduplicate_families_and_merge_identical_sets(self):
        # Deliberately invert test_f1 vs cv_best_score to prove ZERO test-set leakage in selection!
        cands = [
            _dummy_candidate("Tfidf_m1", "m1", "Tfidf", cv_score=0.95, test_f1=0.50),
            _dummy_candidate("Count_m1", "m1", "Count", cv_score=0.94, test_f1=0.99),  # same model_id m1!
            _dummy_candidate("Tfidf_m2", "m2", "Tfidf", cv_score=0.90, test_f1=0.60),
            _dummy_candidate("Tfidf_m3", "m3", "Tfidf", cv_score=0.85, test_f1=0.70),
            _dummy_candidate("Tfidf_m4", "m4", "Tfidf", cv_score=0.80, test_f1=0.80),
            _dummy_candidate("Tfidf_m5", "m5", "Tfidf", cv_score=0.75, test_f1=0.98),
        ]

        cfg = EnsembleConfig(
            enabled=True,
            k=3,
            presets=["top_k", "mid_k", "bottom_k", "first_mid_bottom", "all"],
            deduplicate_by_model_id=True,
        )
        selected, skipped = resolve_ensemble_sets(cands, cfg)
        self.assertEqual(skipped, [])
        by_name = {s.name: [m.slug for m in s.members] for s in selected}

        # Unique CV-ranked pool is [m1(0.95), m2(0.90), m3(0.85), m4(0.80), m5(0.75)] — Count_m1 excluded!
        self.assertEqual(by_name["top_k_3"], ["Tfidf_m1", "Tfidf_m2", "Tfidf_m3"])
        self.assertEqual(by_name["mid_k_3"], ["Tfidf_m2", "Tfidf_m3", "Tfidf_m4"])
        self.assertEqual(by_name["bottom_k_3"], ["Tfidf_m3", "Tfidf_m4", "Tfidf_m5"])
        self.assertEqual(by_name["first_mid_bottom"], ["Tfidf_m1", "Tfidf_m3", "Tfidf_m5"])
        self.assertEqual(len(by_name["all"]), 5)

        # When only 3 unique models exist, presets resolving to identical sets merge via aliases (no duplicate work)
        small_selected, _ = resolve_ensemble_sets(cands[:4], cfg)  # unique pool: m1, m2, m3
        self.assertEqual(len(small_selected), 1)
        self.assertEqual(small_selected[0].name, "top_k_3")
        self.assertIn("mid_k_3", small_selected[0].aliases)
        self.assertIn("bottom_k_3", small_selected[0].aliases)
        self.assertIn("first_mid_bottom", small_selected[0].aliases)

        # Custom IDs resolving to the same underlying slug raise ConfigError YAM-CFG-011
        bad_custom = EnsembleConfig(
            enabled=True,
            presets=[],
            custom_sets={"collide": ["m1", "Tfidf_m1"]},
        )
        with self.assertRaises(ConfigError) as ctx:
            resolve_ensemble_sets(cands, bad_custom)
        self.assertEqual(ctx.exception.code, "YAM-CFG-011")

        # Regression Nit 1: order-independent resolution for short ID + explicit alternate slug
        order_a = EnsembleConfig(enabled=True, presets=[], custom_sets={"mix": ["m1", "Count_m1"]})
        order_b = EnsembleConfig(enabled=True, presets=[], custom_sets={"mix": ["Count_m1", "m1"]})
        sel_a, _ = resolve_ensemble_sets(cands, order_a)
        sel_b, _ = resolve_ensemble_sets(cands, order_b)
        self.assertEqual({m.slug for m in sel_a[0].members}, {"Tfidf_m1", "Count_m1"})
        self.assertEqual({m.slug for m in sel_b[0].members}, {"Tfidf_m1", "Count_m1"})

        # Runtime backstop B1: direct mutated custom_sets collision raises ConfigError YAM-CFG-011
        mutated = EnsembleConfig.model_construct(
            enabled=True,
            k=2,
            presets=[],
            model_ids=[],
            custom_sets={"my mix": ["m1", "m2"], "my_mix": ["m3", "m4"]},
            methods=["hard_voting"],
            deduplicate_by_model_id=True,
            calibrate_for_soft_voting=True,
            stacking_final_estimator="logistic_regression",
            cv_folds=2,
        )
        with self.assertRaises(ConfigError) as ctx_col:
            resolve_ensemble_sets(cands, mutated)
        self.assertEqual(ctx_col.exception.code, "YAM-CFG-011")

    def test_soft_voting_respects_calibrate_flag_for_non_probabilistic_models(self):
        rows = []
        for i in range(12):
            rows.append({"title": f"r{i}", "content": f"hospital clinical vaccine trial {i}", "label": "real"})
            rows.append({"title": f"f{i}", "content": f"miracle hoax scam conspiracy {i}", "label": "fake"})
        df = pd.DataFrame(rows)
        split = split_train_test_leak_free(
            df,
            title_column="title",
            content_column="content",
            label_column="label",
            test_size=0.25,
            max_elements=24,
            random_state=42,
        )
        cands = [
            _dummy_candidate(
                "Tfidf_lr",
                "lr",
                "Tfidf",
                0.95,
                0.90,
                Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(random_state=42))]),
            ),
            _dummy_candidate(
                "Tfidf_svc",
                "svc",
                "Tfidf",
                0.92,
                0.88,
                Pipeline([("vec", TfidfVectorizer()), ("clf", LinearSVC(random_state=42))]),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            # calibrate_for_soft_voting=False skips soft_voting cleanly with diagnostic note
            res_skip = run_ensemble_tournament(
                cands,
                split,
                config=EnsembleConfig(
                    enabled=True,
                    k=2,
                    presets=["top_k"],
                    methods=["soft_voting"],
                    calibrate_for_soft_voting=False,
                ),
                cv_splitter=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
                scoring="f1_macro",
                runtime=RuntimeConfig(n_jobs=1, random_state=42),
                output_dir=Path(tmp) / "skip",
            )
            self.assertTrue(res_skip.results_df.empty)
            self.assertTrue(any("no predict_proba" in note for note in res_skip.skipped_notes))

            # calibrate_for_soft_voting=True auto-calibrates LinearSVC and succeeds
            res_cal = run_ensemble_tournament(
                cands,
                split,
                config=EnsembleConfig(
                    enabled=True,
                    k=2,
                    presets=["top_k"],
                    methods=["soft_voting"],
                    calibrate_for_soft_voting=True,
                ),
                cv_splitter=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
                scoring="f1_macro",
                runtime=RuntimeConfig(n_jobs=1, random_state=42),
                output_dir=Path(tmp) / "cal",
            )
            self.assertEqual(len(res_cal.results_df), 1)
            self.assertEqual(res_cal.results_df.iloc[0]["method"], "soft_voting")

    def test_end_to_end_pipeline_ensemble_tournament_report_and_verified_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "news.csv"
            rows = []
            for i in range(18):
                rows.append(
                    {
                        "title": f"clinical report {i}",
                        "content_text": f"hospital peer reviewed vaccine medical study evidence {i}",
                        "label": "real",
                    }
                )
                rows.append(
                    {
                        "title": f"viral hoax {i}",
                        "content_text": f"secret miracle scam rumor fake conspiracy potion {i}",
                        "label": "fake",
                    }
                )
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            cfg_path = root / "ens_cfg.yml"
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
                        "classification": {
                            "enabled": True,
                            "elements": 36,
                            "test_size": 0.25,
                            "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
                            "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
                            "models": {
                                "lr": {"name": "Logistic Regression", "class": "LogisticRegression", "parameters": {"clf__C": [1.0]}},
                                "mnb": {"name": "Multinomial NB", "class": "MultinomialNB", "parameters": {"clf__alpha": [1.0]}},
                                "svc": {"name": "LinearSVC", "class": "LinearSVC", "parameters": {"clf__C": [1.0]}},
                                "rf": {"name": "Random Forest", "class": "RandomForestClassifier", "parameters": {"clf__n_estimators": [10]}},
                            },
                            "vectorizers": {
                                "TfidfVectorizer": {"parameters": {"TfidfVectorizer__ngram_range": [[1, 1]]}}
                            },
                            "ensembles": {
                                "enabled": True,
                                "k": 3,
                                "presets": ["top_k", "bottom_k", "mid_k", "first_mid_bottom"],
                                "custom_sets": {"my_mix": ["mnb", "rf", "lr"]},
                                "methods": ["hard_voting", "soft_voting", "stacking"],
                                "calibrate_for_soft_voting": True,
                                "cv_folds": 2,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            out = run_pipeline(cfg_path, detect_language=False)
            run_dir = Path(out["run_dir"])
            ens_csv = run_dir / "classification" / "ensembles" / "ensemble_results.csv"
            self.assertTrue(ens_csv.is_file())
            ens_df = pd.read_csv(ens_csv)
            self.assertGreaterEqual(len(ens_df), 3)
            self.assertEqual(set(ens_df["method"].tolist()), {"hard_voting", "soft_voting", "stacking"})
            self.assertIn("delta_vs_best_base", ens_df.columns)

            # Manifest records ensemble:* SHA-256 hashes
            manifest = json.loads(Path(out["manifest"]).read_text(encoding="utf-8"))
            ens_keys = [k for k in manifest["artifacts"] if k.startswith("ensemble:")]
            self.assertEqual(len(ens_keys), len(ens_df))

            # Classification report renders Ensemble Tournament section & chart
            cls_report_path = next(p for p in out["reports"] if "classification" in p)
            cls_html = Path(cls_report_path).read_text(encoding="utf-8")
            self.assertIn("Ensemble Tournament", cls_html)
            self.assertIn("Tournament Champion", cls_html)
            self.assertIn("Tournament Leaderboard", cls_html)

            # Verified predict auto-discovers manifest 3 levels up & classifies using hard_voting and champion
            hard_row = ens_df[ens_df["method"] == "hard_voting"].iloc[0]
            hard_path = Path(out["model_paths"][str(hard_row["ensemble_id"])])
            hard_preds = predict_texts(
                [
                    "hospital peer reviewed vaccine medical study evidence",
                    "secret miracle scam rumor fake conspiracy potion",
                ],
                model_path=hard_path,
            )
            self.assertEqual(hard_preds["predicted_label"].tolist(), ["real", "fake"])
            self.assertTrue(hard_preds["confidence"].isna().all())

            champ_slug = str(ens_df.iloc[0]["ensemble_id"])
            champ_path = Path(out["model_paths"][champ_slug])
            self.assertTrue(champ_path.is_file())
            preds = predict_texts(
                [
                    "hospital peer reviewed vaccine medical study evidence",
                    "secret miracle scam rumor fake conspiracy potion",
                ],
                model_path=champ_path,
            )
            self.assertEqual(preds["predicted_label"].tolist(), ["real", "fake"])

            # Tampered ensemble .joblib is rejected before unpickling (YAM-RUN-006)
            champ_path.write_bytes(champ_path.read_bytes() + b"tamper")
            with self.assertRaises(StepExecutionError) as ctx:
                predict_texts(["test"], model_path=champ_path)
            self.assertEqual(ctx.exception.code, "YAM-RUN-006")


if __name__ == "__main__":
    unittest.main()
