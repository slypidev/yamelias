import tempfile
import unittest
from pathlib import Path

from yamelias.report.engine import ReportEngine, merge_reports


class TestReportSecurityAndRendering(unittest.TestCase):
    def test_table_cells_escape_xss_and_label_badge_and_unique_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng1 = ReportEngine(title="Classification Report", output_dir=tmp)
            eng1.add_label("Model A", hide_label_badge=False)
            eng1.add_section("Model A", "Failures")
            eng1.add_table(
                "Model A",
                "Failures",
                columns=["text", "label"],
                rows=[{"text": '<script>alert("xss")</script> safe tweet', "label": "fake"}],
            )
            html_path_1, json_path_1 = eng1.render()

            eng2 = ReportEngine(title="Classification Report", output_dir=tmp)
            eng2.add_label("Model B", hide_label_badge=True)
            html_path_2, _ = eng2.render()

            # Unique filenames even when generated within the same second
            self.assertNotEqual(html_path_1, html_path_2)
            self.assertTrue(json_path_1.exists())

            html1 = html_path_1.read_text(encoding="utf-8")
            self.assertNotIn('<script>alert("xss")</script>', html1)
            self.assertIn("&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;", html1)
            self.assertIn('<span class="label-badge">Label</span>', html1)

            html2 = html_path_2.read_text(encoding="utf-8")
            self.assertNotIn('<span class="label-badge">Label</span>', html2)

    def test_merge_reports_uses_sandbox_and_valid_escaped_srcdoc(self):
        with tempfile.TemporaryDirectory() as tmp:
            r1 = Path(tmp) / "r1.html"
            r1.write_text(
                '<!DOCTYPE html><html><head><style>body{}</style></head>'
                '<body><h1>Classification Report</h1><p>Quote "test"</p></body></html>',
                encoding="utf-8",
            )
            merged_path = merge_reports([r1], output_dir=tmp)
            merged_html = merged_path.read_text(encoding="utf-8")

            self.assertIn('sandbox="allow-scripts"', merged_html)
            self.assertNotIn("allow-same-origin", merged_html)
            # Must NOT have broken tojson double-quote inside srcdoc="..."
            self.assertNotIn('srcdoc=""<style>', merged_html)
            self.assertIn("&lt;h1&gt;Classification Report&lt;/h1&gt;", merged_html)

    def test_merge_reports_blocks_onclick_injection_and_handles_duplicate_stems(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "run1"
            d2 = Path(tmp) / "run2"
            d1.mkdir()
            d2.mkdir()
            # Legal Windows filename attempting JS injection via single quote
            malicious = d1 / "a');alert(document.domain);('.html"
            dup1 = d1 / "same.html"
            dup2 = d2 / "same.html"
            for p, body in (
                (malicious, "<h1>Classification Report</h1><p>one</p>"),
                (dup1, "<h1>Preprocessing Report</h1><p>first</p>"),
                (dup2, "<h1>Preprocessing Report</h1><p>second</p>"),
            ):
                p.write_text(f"<!DOCTYPE html><html><body>{body}</body></html>", encoding="utf-8")

            prev_cwd = os.getcwd()
            try:
                # Also verifies package-relative template loading outside repo CWD
                os.chdir(tmp)
                merged_path = merge_reports([malicious, dup1, dup2], output_dir=tmp)
            finally:
                os.chdir(prev_cwd)

            html = merged_path.read_text(encoding="utf-8")
            self.assertNotIn("switchReport('", html)
            self.assertIn('data-idx="0" onclick="switchReport(Number(this.dataset.idx), this)"', html)
            self.assertIn('data-idx="1" onclick="switchReport(Number(this.dataset.idx), this)"', html)
            self.assertIn('data-idx="2" onclick="switchReport(Number(this.dataset.idx), this)"', html)

    def test_report_supports_metrics_cards_dark_theme_and_sortable_tables_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = ReportEngine(title="Wordclouds Report", output_dir=tmp)
            eng.add_label("Overview", hide_label_badge=True)
            eng.add_section("Overview", "KPIs")
            eng.add_metrics(
                "Overview",
                "KPIs",
                [
                    {"label": "Best F1", "value": "0.9120", "delta": "+0.0320", "tone": "pos"},
                    {"label": "<script>evil()</script>", "value": "10", "delta": ""},
                ],
            )
            html_path, json_path = eng.render()
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("yamelias-theme", html)
            self.assertIn("metrics-grid", html)
            self.assertNotIn("<script>evil()</script>", html)
            self.assertIn("&lt;script&gt;evil()&lt;/script&gt;", html)
            self.assertTrue(json_path.is_file())


if __name__ == "__main__":
    unittest.main()
