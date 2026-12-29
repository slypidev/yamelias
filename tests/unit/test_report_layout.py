"""Draw the HTML reports in a real browser and look for text on top of other text.

Needs Chrome, Chromium or Edge, and no internet: Plotly comes from its Python package.
"""

import inspect
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from html import unescape
from pathlib import Path

import pandas as pd
import plotly

from yamelias.report import charts
from yamelias.report.engine import ReportEngine, merge_reports

DETECTOR = Path(__file__).resolve().parents[1] / "layout" / "overlaps.js"
PLOTLY = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
WIDTHS = (390, 1000, 1320)  # phone, the narrowest screens with the index at the side, desktop
BROWSERS = (
    "google-chrome",
    "chromium",
    "chrome",
    "msedge",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
# Shows every page at every width, opens its sections, and leaves the problems in the page as JSON.
HARNESS = """<!DOCTYPE html><meta charset="utf-8"><body><script>%(detector)s</script><script>
const pages = %(pages)s, found = {};
const wait = ms => new Promise(done => setTimeout(done, ms));
async function measure(name, html, width) {
  const frame = document.createElement("iframe");
  frame.style.cssText = `width:${width}px;height:900px;border:0`;
  frame.srcdoc = html;
  const loaded = new Promise(done => frame.onload = done);
  document.body.append(frame);
  await loaded;
  const doc = frame.contentDocument;
  doc.querySelectorAll(".hidden").forEach(el => el.classList.remove("hidden"));
  if (frame.contentWindow.Plotly) doc.querySelectorAll(".yamelias-plotly").forEach(el => frame.contentWindow.Plotly.Plots.resize(el));
  await wait(150);
  const charts = [...doc.querySelectorAll(".yamelias-plotly")].every(el => el.querySelector(".main-svg"));
  found[`${name} at ${width}px`] = { charts, problems: findOverlaps(doc) };
  frame.remove();
}
addEventListener("unhandledrejection", e => finish({ error: String(e.reason?.stack ?? e.reason) }));
(async () => {
  for (const [name, html] of Object.entries(pages)) for (const width of %(widths)s) await measure(name, html, width);
  finish(found);
})();
function finish(result) {
  const out = document.createElement("pre");
  out.id = "result";
  out.textContent = JSON.stringify(result);
  document.body.replaceChildren(out);
}
</script>"""


def find_browser() -> str | None:
    return next(filter(None, map(shutil.which, BROWSERS)), None)


def inspect_pages(browser: str, pages: dict[str, str]) -> dict[str, dict]:
    """Return what the detector found for every page and width."""
    cdn = f"https://cdn.plot.ly/plotly-{plotly.offline.get_plotlyjs_version()}.min.js"
    local = {name: html.replace(cdn, PLOTLY.as_uri()) for name, html in pages.items()}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder, "harness.html")
        values = {
            "detector": DETECTOR.read_text(encoding="utf-8"),
            "pages": json.dumps(local).replace("</", "<\\/"),
            "widths": list(WIDTHS),
        }
        page.write_text(HARNESS % values, encoding="utf-8")
        done = subprocess.run(
            [
                browser, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                f"--user-data-dir={folder}/profile", "--window-size=1400,1000",
                "--disable-features=IsolateSandboxedIframes", "--virtual-time-budget=60000", "--dump-dom", page.as_uri(),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90, check=False,
        )  # fmt: skip
    _, start, rest = done.stdout.partition('<pre id="result">')
    if not start:
        raise AssertionError(f"The browser returned no result.\n{done.stderr[-2000:]}\n{done.stdout[-500:]}")
    result = json.loads(unescape(rest.partition("</pre>")[0]))
    if "error" in result:
        raise AssertionError(result["error"])
    return result


def sample_charts() -> dict[str, list]:
    """Call every chart builder with long names and many entries, where labels are most likely to collide."""
    vectorizers = ("TfidfVectorizer", "SentenceTransformerVectorizer")
    models = ("Logistic Regression", "Multinomial NB", "Random Forest", "Gradient Boosting", "Linear SVC", "Extra Trees")
    results = pd.DataFrame(
        {
            "vectorizer": vectorizer,
            "model_id": f"model_{i}",
            "model_name": model,
            "test_f1_macro": 0.90 + i / 100,
            "train_f1_macro": 0.99,
            "test_accuracy": 0.91 + i / 100,
            "cv_best_score": 0.89 + i / 100,
            "fit_seconds": 0.4 + i,
        }
        for vectorizer in vectorizers
        for i, model in enumerate(models)
    )
    corners = results.assign(test_f1_macro=[0.999, 0.05] * 6, fit_seconds=[0.1, 0.1, 9.0, 9.0] * 3)
    slugs = [f"{row.vectorizer}_{row.model_id}" for row in results.itertuples()]
    labels = ["real", "fake", "satire", "misleading but partly true"]
    failures = pd.DataFrame(
        {"text": f"text {i % 9}", "model": slug, "true_label": "real"} for slug in slugs for i in range(3, 12)
    )
    counts = {label: 12000 + i for i, label in enumerate(labels)}
    source = "covid_constraint_english_train_and_validation"
    trials = [
        {"num_topics": k, "coherence": 0.4 + k / 100, "perplexity": 120.5 + k, "reconstruction_error": 9.0 - k / 9}
        for k in range(2, 21)
    ]
    ensembles = pd.DataFrame(
        {
            "ensemble_id": f"ensemble_{pick}_{method}",
            "method": method,
            "test_f1_macro": 0.93 + i / 1000,
            "delta_vs_best_base": 0.01,
        }
        for i, pick in enumerate(("top_k_2", "top_k_3", "diverse_k_3"))
        for method in ("hard_voting", "soft_voting", "stacking")
    )
    questions = pd.DataFrame(
        {
            "query_id": f"question_number_{i}",
            "retrieval_ms": 12.5,
            "generation_ms": 1800.0,
            "recall_at_k": 1.0,
            "mrr": 0.5,
            "groundedness": 0.75,
        }
        for i in range(8)
    )
    prompts = pd.DataFrame(
        {
            "prompt_id": f"prompt_number_{i}",
            "base_score": 0.4,
            "tuned_score": 0.9,
            "base_decode_tok_s": 41.0,
            "tuned_decode_tok_s": 39.0,
        }
        for i in range(8)
    )
    comparison = [
        {"vectorizer": row.vectorizer, "model_id": row.model_id, "f1_a": 0.90, "f1_b": 0.92}
        for row in results.itertuples()
    ]
    runs = {"run_a_name": "run_2026-12-29_22-11-05_94cdee", "run_b_name": "run_2026-12-29_23-36-43_615946"}
    stages = [
        {"stage": name, "wall_seconds": 3.0 + i, "corpus_tokens_per_sec": 15000.0 * i}
        for i, name in enumerate(("preprocessing", "wordclouds", "topic_modeling", "classification", "llm", "rag"))
    ]
    matrix = [[1200, 3, 0, 14]] * 4
    epochs = [{"epoch": i / 2, "train_loss": 1 / (i + 1), "eval_loss": 1.1 / (i + 1)} for i in range(9)]
    c = charts
    return {
        "build_label_distribution_chart": [
            c.build_label_distribution_chart(counts, counts, source_name=source, sampled=True)
        ],
        "build_word_count_histogram_chart": [
            c.build_word_count_histogram_chart([*range(300)], [*range(200)], source_name=source)
        ],
        "build_pos_distribution_chart": [
            c.build_pos_distribution_chart({f"TAG{i}": 100 * i + 1 for i in range(20)}, source_name=source)
        ],
        "build_topic_trials_chart": [
            c.build_topic_trials_chart(trials, label=labels[-1], engine=engine) for engine in ("lda", "nmf")
        ],
        "build_classification_comparison_chart": [c.build_classification_comparison_chart(results)],
        "build_train_vs_test_f1_chart": [c.build_train_vs_test_f1_chart(results)],
        "build_overfitting_gap_chart": [c.build_overfitting_gap_chart(results)],
        "build_interactive_confusion_matrix_chart": [
            c.build_interactive_confusion_matrix_chart(dict.fromkeys(slugs, matrix), labels)
        ],
        "build_confusion_matrix_chart": [c.build_confusion_matrix_chart(matrix, labels, model_slug=slugs[-1])],
        "build_efficiency_scatter_chart": [c.build_efficiency_scatter_chart(frame) for frame in (results, corners)],
        "build_fails_per_model_chart": [c.build_fails_per_model_chart(failures)],
        "build_failures_per_text_dist_chart": [c.build_failures_per_text_dist_chart(failures)],
        "build_run_comparison_chart": [c.build_run_comparison_chart(comparison, **runs)],
        "build_benchmark_stage_chart": [c.build_benchmark_stage_chart(stages)],
        "build_ensemble_tournament_chart": [
            c.build_ensemble_tournament_chart(ensembles, best_base_f1=0.92, best_base_slug=slugs[-1])
        ],
        "build_llm_training_curve_chart": [
            c.build_llm_training_curve_chart(epochs, model_name="Qwen/Qwen2.5-0.5B-Instruct")
        ],
        "build_rag_latency_breakdown_chart": [c.build_rag_latency_breakdown_chart(questions)],
        "build_rag_retrieval_scores_chart": [c.build_rag_retrieval_scores_chart(questions)],
        "build_llm_prompt_benchmark_score_chart": [c.build_llm_prompt_benchmark_score_chart(prompts)],
        "build_llm_prompt_benchmark_speed_chart": [c.build_llm_prompt_benchmark_speed_chart(prompts)],
    }


class ReportLayout(unittest.TestCase):
    def setUp(self) -> None:
        self.browser = find_browser()
        if not self.browser:
            self.assertNotIn("GITHUB_ACTIONS", os.environ, "GitHub's machines have Chrome: it was not found.")
            self.skipTest("Needs Chrome, Chromium or Edge")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def chart_page(self, name: str, figures: list) -> str:
        report = ReportEngine(title=name, output_dir=self.folder)
        report.add_label("A label")
        report.add_section("A label", "Charts")
        for figure in figures:
            self.assertIsNotNone(figure, name)
            report.add_plotly("A label", "Charts", figure)
        report.add_section("A label", "Another section")
        return report.render()[0].read_text(encoding="utf-8")

    def test_the_detector_sees_what_a_reader_would(self) -> None:
        def page(body: str) -> str:
            return f"<!DOCTYPE html><style>body{{margin:0;font:16px Arial}}p{{margin:0}}</style>{body}"

        svg = '<svg width="300" height="200" style="font:16px Arial">{}</svg>'
        clip = '<clipPath id="c"><rect width="30" height="200"/></clipPath>'
        note = '<text class="annotation-text" x="9" y="50">Best</text>'
        shorten = "overflow:hidden;white-space:nowrap;text-overflow:ellipsis"
        slanted = "".join(f'<text transform="translate({x},20) rotate(60)">a long label</text>' for x in (40, 70, 100))
        found = inspect_pages(
            self.browser,
            {
                "clean": page("<p>one</p><p>two</p><button>three</button>"),
                "slanted labels": page(svg.format(slanted)),
                "scrolled away": page(f'<div style="height:30px;overflow:auto">{"<p>row</p>" * 9}</div><p>next</p>'),
                "text on text": page('<p>one</p><p style="margin-top:-12px">two</p>'),
                "chart text": page(svg.format('<text x="9" y="50">title</text><text x="20" y="54">legend</text>')),
                "cut off": page(svg.format('<text x="280" y="50">too long</text>')),
                "cut off by a box": page('<p style="width:40px;overflow:hidden;white-space:nowrap">too long to read</p>'),
                "cut off by a clip": page(svg.format(clip + '<g clip-path="url(#c)"><text x="9" y="50">too long</text></g>')),
                "point on text": page(svg.format(note + '<g class="scatterlayer"><path class="point" d="M20,40h12v12h-12z"/></g>')),
                "shortened": page(f'<p style="width:40px;{shorten}">too long to read</p>'),
                "too wide": page('<div style="width:2000px">x</div>'),
            },
        )
        problems = {name.rpartition(" at ")[0]: " ".join(result["problems"]) for name, result in found.items()}
        for name in ("clean", "slanted labels", "scrolled away", "shortened"):
            self.assertEqual(problems[name], "", name)
        for name in ("text on text", "chart text", "point on text"):
            self.assertIn("overlap", problems[name], name)
        for name in ("cut off", "cut off by a box", "cut off by a clip"):
            self.assertIn("cut off", problems[name], name)
        self.assertIn("wider", problems["too wide"])

    def test_nothing_overlaps_in_any_chart(self) -> None:
        samples = sample_charts()
        builders = {name for name, _ in inspect.getmembers(charts, inspect.isfunction) if name.startswith("build_")}
        self.assertEqual(set(samples), builders, "Every chart needs an example in sample_charts().")
        pages = {name: self.chart_page(name, figures) for name, figures in samples.items()}
        for name, figures in samples.items():  # other systems have wider letters
            wider = [figure.update_layout(font_size=13) for figure in figures]
            pages[f"{name} with wider letters"] = self.chart_page(name, wider)
        found = inspect_pages(self.browser, pages)
        self.assertEqual(len(found), len(pages) * len(WIDTHS))
        for name, result in found.items():
            with self.subTest(chart=name):
                self.assertTrue(result["charts"], "The chart was not drawn.")
                self.assertEqual(result["problems"], [])

    def test_nothing_overlaps_in_the_rest_of_a_report(self) -> None:
        name = "a_very_long_name_without_spaces_" * 3
        report = ReportEngine(title=f"Report {name}", output_dir=self.folder)
        for label in ("real", name):
            report.add_label(label, hide_label_badge=False)
            for section in ("Summary", f"Section {name}"):
                report.add_section(label, section, description="What this section shows. " * 9)
                metrics = [{"label": f"Metric {i} {name}", "value": "123456.789", "delta": "+0.1"} for i in range(5)]
                report.add_metrics(label, section, metrics)
                report.add_text(label, section, name * 3)
                rows = [{f"column_{i}": name if i == 3 else i for i in range(14)}] * 30
                report.add_table(label, section, columns=list(rows[0]), rows=rows)
                report.add_html(label, section, "<p>embedded</p>", height=120)
        path = report.render()[0]
        merged = merge_reports([path, path], output_dir=self.folder)
        pages = {"report": path.read_text(encoding="utf-8"), "merged": merged.read_text(encoding="utf-8")}
        for page, result in inspect_pages(self.browser, pages).items():
            with self.subTest(page=page):
                self.assertEqual(result["problems"], [])


if __name__ == "__main__":
    unittest.main()
