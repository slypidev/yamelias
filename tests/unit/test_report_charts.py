import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from yamelias.report.charts import (
    build_classification_comparison_chart,
    build_confusion_matrix_chart,
    build_efficiency_scatter_chart,
    build_label_distribution_chart,
    build_run_comparison_chart,
    build_topic_trials_chart,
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
        self.assertIsNone(build_efficiency_scatter_chart(cls_df.head(1)))

        fig_cm = build_confusion_matrix_chart([[8, 1], [2, 9]], ["fake", "real"], model_slug="Tfidf_lr")
        self.assertIsNotNone(fig_cm)
        self.assertIsNone(build_confusion_matrix_chart([], [], model_slug="none"))

        fig_cmp = build_run_comparison_chart(
            [{"vectorizer": "TfidfVectorizer", "model_id": "lr", "f1_run_a": "0.8000", "f1_run_b": "0.8800"}],
            run_a_name="run_a",
            run_b_name="run_b",
        )
        self.assertIsNotNone(fig_cmp)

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

            soup = BeautifulSoup(html_text, "html.parser")
            spec_scripts = soup.find_all("script", class_="yamelias-plotly-spec")
            self.assertEqual(len(spec_scripts), 2)
            for tag in spec_scripts:
                parsed = json.loads(tag.string or "")
                self.assertIn("data", parsed)
                self.assertIn("layout", parsed)

            # JSON companion stores structured spec cleanly
            json_data = json.loads(json_path.read_text(encoding="utf-8"))
            items = json_data["labels"][0]["sections"][0]["content"]
            self.assertEqual(items[0]["type"], "plotly")
            self.assertIn("data", items[0]["spec"])

            # Merger keeps Plotly script & specs inside the sandboxed body
            merged_path = merge_reports([html_path], output_dir=root / "merged")
            merged_text = merged_path.read_text(encoding="utf-8")
            self.assertIn("cdn.plot.ly/plotly-", merged_text)
            self.assertIn("yamelias-plotly-spec", merged_text)


if __name__ == "__main__":
    unittest.main()
