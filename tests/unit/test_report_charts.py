import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from bs4 import BeautifulSoup

from yamelias.report.charts import (
    build_classification_comparison_chart,
    build_confusion_matrix_chart,
    build_efficiency_scatter_chart,
    build_fails_per_model_chart,
    build_failures_per_text_dist_chart,
    build_interactive_confusion_matrix_chart,
    build_label_distribution_chart,
    build_overfitting_gap_chart,
    build_pos_distribution_chart,
    build_run_comparison_chart,
    build_topic_trials_chart,
    build_train_vs_test_f1_chart,
    build_word_count_histogram_chart,
    format_pipeline_labels,
    summarize_hardest_texts,
)
from yamelias.report.engine import ReportEngine, merge_reports


class TestInteractivePlotlyCharts(unittest.TestCase):
    def test_chart_builders_handle_valid_and_empty_inputs(self):
        self.assertIsNone(build_label_distribution_chart({}, {}, source_name="empty"))
        fig_dist = build_label_distribution_chart(
            {"real": 20, "fake": 15},
            {"real": 18, "fake": 14},
            source_name="news",
        )
        self.assertIsNotNone(fig_dist)
        self.assertEqual(len(fig_dist.data), 2)

        self.assertIsNone(build_topic_trials_chart([], label="real", engine="lda"))
        fig_lda = build_topic_trials_chart(
            [
                {"num_topics": 2, "coherence": 0.42, "perplexity": 120.5},
                {"num_topics": 3, "coherence": 0.51, "perplexity": 110.2},
            ],
            label="real",
            engine="lda",
        )
        self.assertIsNotNone(fig_lda)
        self.assertEqual(len(fig_lda.data), 2)

        fig_nmf = build_topic_trials_chart(
            [
                {"num_topics": 2, "coherence": 0.40, "reconstruction_error": 3.5},
                {"num_topics": 3, "coherence": 0.48, "reconstruction_error": 3.1},
            ],
            label="fake",
            engine="nmf",
        )
        self.assertIsNotNone(fig_nmf)
        self.assertEqual(len(fig_nmf.data), 2)

        self.assertIsNone(build_classification_comparison_chart(pd.DataFrame()))
        cls_df = pd.DataFrame(
            [
                {
                    "vectorizer": "TfidfVectorizer",
                    "model_id": "lr",
                    "model_name": "Logistic Regression",
                    "test_f1_macro": 0.91,
                    "test_accuracy": 0.92,
                    "cv_best_score": 0.89,
                    "fit_seconds": 0.4,
                    "best_params": "{'clf__C': 1.0}",
                },
                {
                    "vectorizer": "CountVectorizer",
                    "model_id": "mnb",
                    "model_name": "Multinomial NB",
                    "test_f1_macro": 0.85,
                    "test_accuracy": 0.86,
                    "cv_best_score": 0.83,
                    "fit_seconds": 0.1,
                    "best_params": "{'clf__alpha': 1.0}",
                },
            ]
        )
        fig_cls = build_classification_comparison_chart(cls_df)
        self.assertIsNotNone(fig_cls)
        self.assertEqual(len(fig_cls.data), 3)

        fig_eff = build_efficiency_scatter_chart(cls_df)
        self.assertIsNotNone(fig_eff)
        # Must include vertical + horizontal median lines and 4 quadrant corner labels
        self.assertEqual(len(fig_eff.layout.shapes), 2)
        self.assertEqual(len(fig_eff.layout.annotations), 4)
        self.assertIsNone(build_efficiency_scatter_chart(cls_df.head(1)))

        # Algorithm_Vectorizer short labels + duplicate disambiguation
        short = format_pipeline_labels(cls_df)
        self.assertEqual(short, ["LogReg_TFIDF", "MNB_Count"])
        dup_df = pd.DataFrame(
            [
                {"vectorizer": "TfidfVectorizer", "model_id": "lr1", "model_name": "Logistic Regression"},
                {"vectorizer": "TfidfVectorizer", "model_id": "lr2", "model_name": "Logistic Regression"},
            ]
        )
        self.assertEqual(format_pipeline_labels(dup_df), ["LogReg_TFIDF (lr1)", "LogReg_TFIDF (lr2)"])

        fig_cm = build_confusion_matrix_chart([[8, 1], [2, 9]], ["fake", "real"], model_slug="Tfidf_lr")
        self.assertIsNotNone(fig_cm)
        self.assertIsNone(build_confusion_matrix_chart([], [], model_slug="none"))

        fig_cmp = build_run_comparison_chart(
            [
                {"vectorizer": "TfidfVectorizer", "model_id": "lr", "f1_run_a": "0.8000", "f1_run_b": "0.8800"},
                {"vectorizer": "CountVectorizer", "model_id": "mnb", "f1_run_a": "—", "f1_run_b": "0.8200"},
            ],
            run_a_name="run_a",
            run_b_name="run_b",
        )
        self.assertIsNotNone(fig_cmp)
        self.assertEqual(list(fig_cmp.data[0].y), [0.8, None])
        self.assertEqual(list(fig_cmp.data[1].y), [0.88, 0.82])
        # All-missing rows return None
        self.assertIsNone(
            build_run_comparison_chart(
                [{"vectorizer": "TfidfVectorizer", "model_id": "lr", "f1_run_a": "—", "f1_run_b": "—"}],
                run_a_name="a",
                run_b_name="b",
            )
        )

        # Numeric-looking class labels force categorical axes
        fig_num_dist = build_label_distribution_chart({"0": 10, "1": 12}, {"0": 9, "1": 11}, source_name="bin")
        self.assertIsNotNone(fig_num_dist)
        self.assertEqual(fig_num_dist.layout.xaxis.type, "category")
        fig_num_cm = build_confusion_matrix_chart([[5, 1], [0, 6]], ["0", "1"], model_slug="m0")
        self.assertIsNotNone(fig_num_cm)
        self.assertEqual(fig_num_cm.layout.xaxis.type, "category")
        self.assertEqual(fig_num_cm.layout.yaxis.type, "category")

    def test_report_engine_plotly_single_script_xss_safety_and_merger_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Report WITHOUT Plotly must NOT include plotly CDN script
            plain = ReportEngine("Plain Report", output_dir=root / "plain")
            plain.add_label("Info")
            plain.add_section("Info", "Text")
            plain.add_text("Info", "Text", "hello")
            plain_html, _ = plain.render()
            self.assertNotIn("cdn.plot.ly/plotly-", plain_html.read_text(encoding="utf-8"))

            # 2. Report WITH two Plotly charts includes Plotly CDN ONCE & escapes hostile labels
            hostile = "</script><img src=x onerror=alert(1)>"
            fig1 = build_label_distribution_chart({hostile: 5}, {hostile: 4}, source_name="xss")
            fig2 = build_confusion_matrix_chart([[4, 0], [1, 3]], [hostile, "real"], model_slug="m1")

            rep = ReportEngine("Classification Report", output_dir=root / "charts")
            rep.add_label("Charts")
            rep.add_section("Charts", "Visuals")
            rep.add_plotly("Charts", "Visuals", fig1, height=360)
            rep.add_plotly("Charts", "Visuals", fig2, height=380)
            html_path, json_path = rep.render()

            html_text = html_path.read_text(encoding="utf-8")
            self.assertEqual(html_text.count("https://cdn.plot.ly/plotly-"), 1)
            self.assertNotIn("<img src=x onerror=alert(1)>", html_text)
            self.assertIn("\\u003c/script\\u003e", html_text)
            # Regression: rethemePlotlyCharts must conditionally retheme yaxis2
            self.assertIn("if (el.layout && el.layout.yaxis2)", html_text)
            self.assertIn('update["yaxis2.gridcolor"] = gridColor', html_text)

            soup = BeautifulSoup(html_text, "html.parser")
            spec_scripts = soup.find_all("script", class_="yamelias-plotly-spec")
            self.assertEqual(len(spec_scripts), 2)
            for tag in spec_scripts:
                parsed = json.loads(tag.string or "")
                self.assertIn("data", parsed)
                self.assertIn("layout", parsed)
                self.assertNotIn("template", parsed["layout"])

            # JSON companion stores structured spec cleanly
            json_data = json.loads(json_path.read_text(encoding="utf-8"))
            items = json_data["labels"][0]["sections"][0]["content"]
            self.assertEqual(items[0]["type"], "plotly")
            self.assertIn("data", items[0]["spec"])
            self.assertEqual(items[0]["spec"]["layout"]["height"], 360)

            # Merger keeps Plotly script & specs inside the sandboxed body
            merged_path = merge_reports([html_path], output_dir=root / "merged")
            merged_text = merged_path.read_text(encoding="utf-8")
            self.assertIn("cdn.plot.ly/plotly-", merged_text)
            self.assertIn("yamelias-plotly-spec", merged_text)

    def test_classification_run_populates_best_confusion_matrix_and_slug(self):
        from yamelias.classification.pipeline import run_classification
        from yamelias.core.config import (
            ClassificationConfig,
            CVConfig,
            ModelSpecConfig,
            RuntimeConfig,
            SearchConfig,
            VectorizerSpecConfig,
        )

        rows = []
        for i in range(12):
            rows.append({"title": f"clinical study {i}", "content": f"hospital vaccine trial {i}", "label": "real"})
            rows.append({"title": f"miracle hoax {i}", "content": f"conspiracy scam viral {i}", "label": "fake"})
        df = pd.DataFrame(rows)
        cfg = ClassificationConfig(
            enabled=True,
            elements=24,
            test_size=0.25,
            cv=CVConfig(method="stratified_kfold", parameters={"n_splits": 2, "shuffle": True}),
            search=SearchConfig(method="grid", parameters={"scoring": "f1_macro"}),
            models={"lr": ModelSpecConfig(name="LR", **{"class": "LogisticRegression", "parameters": {"clf__C": [1.0]}})},
            vectorizers={"TfidfVectorizer": VectorizerSpecConfig(parameters={"TfidfVectorizer__ngram_range": [[1, 1]]})},
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = run_classification(df, cfg, RuntimeConfig(n_jobs=1, random_state=42), output_dir=tmp)
            self.assertEqual(res.best_model_slug, "TfidfVectorizer_lr")
            self.assertIn("train_f1_macro", res.results_df.columns)
            self.assertIn("f1_gap", res.results_df.columns)
            self.assertIn("TfidfVectorizer_lr", res.confusion_matrices)
            self.assertIsNotNone(res.best_confusion_matrix)
            assert res.best_confusion_matrix is not None
            self.assertEqual(len(res.best_confusion_matrix), 2)
            self.assertEqual(sum(sum(r) for r in res.best_confusion_matrix), 6)

    def test_legacy_parity_overfitting_dropdown_cm_fails_and_preprocessing_charts(self):
        # 1. Train vs Test F1 + Overfitting gap thresholds (-0.05 / -0.12)
        df = pd.DataFrame(
            [
                {
                    "vectorizer": "TfidfVectorizer",
                    "model_id": "lr",
                    "model_name": "LR",
                    "train_f1_macro": 0.99,
                    "test_f1_macro": 0.80,
                    "f1_gap": -0.19,
                },
                {
                    "vectorizer": "CountVectorizer",
                    "model_id": "mnb",
                    "model_name": "MNB",
                    "train_f1_macro": 0.88,
                    "test_f1_macro": 0.86,
                    "f1_gap": -0.02,
                },
            ]
        )
        fig_tt = build_train_vs_test_f1_chart(df)
        self.assertIsNotNone(fig_tt)
        self.assertEqual(len(fig_tt.data), 2)

        fig_gap = build_overfitting_gap_chart(df)
        self.assertIsNotNone(fig_gap)
        # 1 bar trace + 3 real legend-toggleable x2 reference lines (-0.05, -0.12, median), zero static shapes/annotations
        self.assertEqual(len(fig_gap.data), 4)
        self.assertEqual(len(fig_gap.layout.shapes or ()), 0)
        self.assertEqual(len(fig_gap.layout.annotations or ()), 0)
        for trace in fig_gap.data[1:]:
            self.assertEqual(trace.xaxis, "x2")
            self.assertEqual(list(trace.x), [0.0, 1.0])

        # 2. Multi-model interactive confusion matrix has updatemenus dropdown
        fig_cm = build_interactive_confusion_matrix_chart(
            {"Tfidf_lr": [[5, 1], [0, 6]], "Count_mnb": [[4, 2], [1, 5]]},
            ["fake", "real"],
        )
        self.assertIsNotNone(fig_cm)
        self.assertEqual(len(fig_cm.data), 2)
        self.assertTrue(fig_cm.data[0].visible)
        self.assertFalse(fig_cm.data[1].visible)
        self.assertEqual(len(fig_cm.layout.updatemenus), 1)
        self.assertEqual(len(fig_cm.layout.updatemenus[0].buttons), 2)
        # The page shows the title: a button that sets one would draw it over the chart.
        self.assertNotIn("title", str(fig_cm.layout.updatemenus[0].buttons))

        with tempfile.TemporaryDirectory() as tmp:  # a figure that only describes one axis
            rep = ReportEngine("Axes", output_dir=tmp)
            rep.add_label("A")
            rep.add_section("A", "B")
            rep.add_plotly("A", "B", go.Figure(go.Bar(x=["a"], y=[1])).update_layout(xaxis_title="X"))
            text = rep.render()[0].read_text(encoding="utf-8")
            self.assertEqual(text.count('"automargin": true'), 2)

        # 3. Failure analysis charts & hardest texts ranking
        failures = pd.DataFrame(
            [
                {"model": "Tfidf_lr", "true_label": "real", "predicted_label": "fake", "text": "hard text A"},
                {"model": "Count_mnb", "true_label": "real", "predicted_label": "fake", "text": "hard text A"},
                {"model": "Count_mnb", "true_label": "fake", "predicted_label": "real", "text": "text B"},
            ]
        )
        fig_fails = build_fails_per_model_chart(failures)
        self.assertIsNotNone(fig_fails)
        fig_dist = build_failures_per_text_dist_chart(failures)
        self.assertIsNotNone(fig_dist)
        hardest = summarize_hardest_texts(failures)
        self.assertEqual(hardest.iloc[0]["text"], "hard text A")
        self.assertEqual(int(hardest.iloc[0]["models_failed_count"]), 2)

        # 4. Preprocessing word-count histogram & POS bar chart
        self.assertIsNone(build_word_count_histogram_chart([], [], source_name="empty"))
        fig_wc = build_word_count_histogram_chart([10, 20, 30], [6, 12, 18], source_name="news")
        self.assertIsNotNone(fig_wc)
        self.assertEqual(len(fig_wc.data), 2)

        self.assertIsNone(build_pos_distribution_chart({}, source_name="empty"))
        fig_pos = build_pos_distribution_chart({"NOUN": 40, "VERB": 22}, source_name="news")
        self.assertIsNotNone(fig_pos)

        # 5. Dynamic height preserved when add_plotly height=None & updatemenus dark/light retheme present
        with tempfile.TemporaryDirectory() as tmp:
            rep = ReportEngine("Classification Report", output_dir=tmp)
            rep.add_label("CM")
            rep.add_section("CM", "Interactive")
            rep.add_plotly("CM", "Interactive", fig_cm, title="Per-Model CM")
            html_path, _ = rep.render()
            text = html_path.read_text(encoding="utf-8")
            self.assertIn("Per-Model CM", text)
            self.assertNotIn("Interactive Confusion Matrix", text)  # one title, not one more inside the chart
            self.assertIn("updatemenus[${idx}].bgcolor", text)
            self.assertIn("hoverlabel.bgcolor", text)

        # 6. Regression: profile_dataset handles unhashable list/dict columns cleanly (JSON/Parquet inputs)
        from yamelias.preprocessing.pipeline import profile_dataset

        nested_df = pd.DataFrame(
            {
                "content": ["hello world", "second row"],
                "label": ["real", "fake"],
                "tags": [["a", "b"], ["a", "b"]],
                "meta": [{"k": 1}, {"k": 2}],
            }
        )
        prof = profile_dataset(nested_df, text_column="content", label_column="label")
        col_map = {c["column"]: c for c in prof["column_info"]}
        self.assertEqual(col_map["tags"]["unique_values"], 1)
        self.assertEqual(col_map["meta"]["unique_values"], 2)


if __name__ == "__main__":
    unittest.main()
