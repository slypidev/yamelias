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

            self.assertIn('sandbox="allow-scripts allow-downloads"', merged_html)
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

    def test_phase1_toc_uses_safe_js_buttons_without_hash_links_and_supports_single_label_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = ReportEngine(title="Classification Report", output_dir=tmp)
            eng.add_label('Overview <img src=x onerror=alert(1)>', hide_label_badge=True)
            for idx in range(6):
                title = f'Section {idx} "quoted"'
                eng.add_section('Overview <img src=x onerror=alert(1)>', title, collapsed=(idx > 0))
                eng.add_text('Overview <img src=x onerror=alert(1)>', title, f"Body {idx}")
            html_path, _ = eng.render()
            html = html_path.read_text(encoding="utf-8")

            # Critical Colab/srcdoc crash fix: ZERO raw fragment <a href="#..."> anchors
            self.assertNotIn('href="#', html)
            self.assertIn('data-target="label-0"', html)
            self.assertIn('data-target="section-0-0"', html)
            self.assertIn('data-target="section-0-5"', html)
            self.assertIn('id="section-0-5"', html)
            self.assertIn("scrollToTarget", html)
            self.assertIn("expandContainer", html)
            self.assertIn("IntersectionObserver", html)
            self.assertIn("prefers-reduced-motion", html)
            # Filter input rendered for >= 6 index items
            self.assertIn('id="toc-filter"', html)
            # XSS escaped in TOC label button
            self.assertNotIn("<img src=x onerror=alert(1)>", html)

    def test_phase1_merged_report_uses_standards_mode_single_load_listener_and_sidebar_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = ReportEngine(title="Topic Modeling Report", output_dir=tmp)
            eng.add_label("fake")
            eng.add_section("fake", "Topics")
            eng.add_table("fake", "Topics", ["topic", "terms"], [{"topic": 0, "terms": "hoax"}])
            r_html, _ = eng.render()

            merged_path = merge_reports([r_html], output_dir=tmp)
            merged_html = merged_path.read_text(encoding="utf-8")

            # Standards Mode doctype preserved inside escaped srcdoc
            self.assertIn("&lt;!DOCTYPE html&gt;", merged_html)
            # Single permanent load listener (no duplicate { once: true } listener in switchReport)
            self.assertNotIn("{ once: true }", merged_html)
            # Collapsible sidebar + Plotly resize message + sentence-case report type
            self.assertIn('id="sidebar-toggle"', merged_html)
            self.assertIn("yamelias-resize", merged_html)
            self.assertIn("Topic modeling", merged_html)
            self.assertIn('sandbox="allow-scripts allow-downloads"', merged_html)
            self.assertNotIn("allow-same-origin", merged_html)

            # Body-less HTML fragment also receives HTML5 Standards Mode wrapper
            frag = Path(tmp) / "frag.html"
            frag.write_text("<h1>Classification Report</h1><p>Fragment only</p>", encoding="utf-8")
            merged_frag = merge_reports([frag], output_dir=tmp).read_text(encoding="utf-8")
            self.assertIn("&lt;!DOCTYPE html&gt;&lt;html lang=&#34;en&#34;&gt;", merged_frag)
            self.assertIn("&lt;body&gt;&lt;h1&gt;Classification Report&lt;/h1&gt;", merged_frag)

    def test_phase1_nit_fixes_valid_button_markup_csv_safety_scrollspy_and_transitive_sort(self):
        from bs4 import BeautifulSoup

        with tempfile.TemporaryDirectory() as tmp:
            eng = ReportEngine(title="Classification Report", output_dir=tmp)
            eng.add_label("Overview")
            eng.add_section("Overview", "Leaderboard")
            eng.add_table("Overview", "Leaderboard", ["text", "score"], [{"text": "=SUM(A1)", "score": -0.14}])
            html_path, _ = eng.render()
            html = html_path.read_text(encoding="utf-8")

            # Valid HTML5: no block <div>/<h2>/<h3> inside <button>
            soup = BeautifulSoup(html, "html.parser")
            for btn in soup.find_all("button"):
                self.assertEqual(btn.find_all(["div", "h2", "h3"]), [])

            # CSV formula-injection guard, UTF-8 BOM + CRLF, fallback viewer, scrollspy priority & column-wide sort
            self.assertIn("isPlainNumber", html)
            self.assertIn("\\uFEFF", html)
            self.assertIn("\\r\\n", html)
            self.assertIn('data-csv-action="view"', html)
            self.assertIn('class="csv-fallback hidden"', html)
            self.assertIn("const sections = visible.filter", html)
            self.assertIn("const isNumericCol =", html)


if __name__ == "__main__":
    unittest.main()
