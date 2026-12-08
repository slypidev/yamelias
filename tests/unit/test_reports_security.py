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


if __name__ == "__main__":
    unittest.main()
