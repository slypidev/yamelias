"""Autoescaped HTML + structured JSON report engine and sandboxed report merger."""

from __future__ import annotations

import importlib.resources
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import jinja2
import pandas as pd
from bs4 import BeautifulSoup
from markupsafe import Markup

from yamelias.core.errors import StepExecutionError


def _default_templates_dir() -> Path:
    """Resolve packaged templates first, independent of current working directory."""
    pkg_templates = Path(str(importlib.resources.files("yamelias.report") / "templates"))
    if pkg_templates.is_dir():
        return pkg_templates
    candidates = [
        Path(__file__).resolve().parents[3] / "templates",
        Path.cwd() / "templates",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise StepExecutionError(
        code="YAM-RUN-004",
        origin="report.templates",
        cause="Could not locate templates directory containing report.html.j2.",
    )


def _plotly_js_version() -> str:
    try:
        from plotly.offline import get_plotlyjs_version

        return str(get_plotlyjs_version())
    except Exception:
        return "2.35.2"


def _make_jinja_env(templates_dir: Path) -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(templates_dir)),
        autoescape=jinja2.select_autoescape(enabled_extensions=("html", "htm", "j2", "xml")),
    )


class ReportEngine:
    """Build structured JSON + autoescaped standalone HTML reports."""

    def __init__(
        self,
        title: str,
        *,
        output_dir: str | Path = "reports",
        template_name: str = "report.html.j2",
        templates_dir: str | Path | None = None,
    ) -> None:
        self.title = title
        self.output_dir = Path(output_dir)
        self.template_name = template_name
        self.templates_dir = Path(templates_dir) if templates_dir else _default_templates_dir()
        self.date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._uid = uuid.uuid4().hex[:6]
        self.labels: dict[str, dict[str, Any]] = {}
        self._has_plotly = False

    def add_label(
        self,
        name: str,
        *,
        hide_label_badge: bool = True,
        collapsible: bool = True,
        collapsed: bool = False,
    ) -> None:
        self.labels[name] = {
            "name": name,
            "collapsible": collapsible,
            "collapsed": collapsed,
            "hide_label_badge": hide_label_badge,
            "sections": [],
        }

    def add_section(
        self,
        label_name: str,
        title: str,
        *,
        collapsible: bool = True,
        collapsed: bool = False,
        description: str | None = None,
    ) -> None:
        self.labels[label_name]["sections"].append(
            {
                "title": title,
                "collapsible": collapsible,
                "collapsed": collapsed,
                "description": description,
                "content": [],
            }
        )

    def add_content(self, label_name: str, section_title: str, item: dict[str, Any]) -> None:
        section = next(
            s for s in self.labels[label_name]["sections"] if s["title"] == section_title
        )
        section["content"].append(item)

    def add_text(self, label_name: str, section_title: str, text: str) -> None:
        self.add_content(label_name, section_title, {"type": "text", "data": str(text)})

    def add_metrics(
        self,
        label_name: str,
        section_title: str,
        metrics: list[dict[str, Any]],
    ) -> None:
        """Add a responsive KPI metric grid section item."""
        self.add_content(
            label_name,
            section_title,
            {"type": "metrics", "metrics": list(metrics)},
        )

    def add_plotly(
        self,
        label_name: str,
        section_title: str,
        figure: Any,
        *,
        height: int | None = None,
        title: str | None = None,
    ) -> None:
        """Add an interactive Plotly figure using a single shared Plotly JS bundle."""
        if figure is None:
            return
        spec = json.loads(figure.to_json())
        layout = spec.setdefault("layout", {})
        layout.pop("template", None)
        if height is not None:
            layout["height"] = int(height)
        # The page shows the title above the chart: inside, a long one covers the legend.
        own_title = (layout.pop("title", None) or {}).get("text")
        _reserve_room_for_labels(layout)
        self._has_plotly = True
        self.add_content(
            label_name,
            section_title,
            {
                "type": "plotly",
                "spec": spec,
                "height": int(layout.get("height", 400)),
                "title": title or own_title,
            },
        )

    def add_html(
        self,
        label_name: str,
        section_title: str,
        data: str,
        *,
        use_iframe: bool = True,
        height: int = 600,
        title: str | None = None,
        trusted: bool = False,
    ) -> None:
        """Embed HTML fragment; only trusted inline fragments bypass autoescaping via Markup."""
        payload = Markup(data) if (trusted and not use_iframe) else str(data)
        self.add_content(
            label_name,
            section_title,
            {
                "type": "html",
                "data": payload,
                "use_iframe": use_iframe,
                "height": height,
                "title": title,
            },
        )

    def add_table(
        self,
        label_name: str,
        section_title: str,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> None:
        self.add_content(
            label_name,
            section_title,
            {"type": "table", "columns": columns, "rows": rows},
        )

    def add_df_as_table(
        self,
        label_name: str,
        section_title: str,
        df: pd.DataFrame,
        *,
        max_rows: int = 100,
        decimals: int = 4,
    ) -> None:
        trimmed = df.head(max_rows).copy()
        trimmed = trimmed.map(lambda x: round(x, decimals) if isinstance(x, float) else x)
        self.add_table(
            label_name,
            section_title,
            columns=list(trimmed.columns),
            rows=trimmed.to_dict(orient="records"),
        )

    def render(self) -> tuple[Path, Path]:
        """Write both unique ``.html`` and structured ``.json`` report files."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"report_{self.date}_{self._uid}"
        html_path = self.output_dir / f"{stem}.html"
        json_path = self.output_dir / f"{stem}.json"

        env = _make_jinja_env(self.templates_dir)
        template = env.get_template(self.template_name)
        labels_list = list(self.labels.values())
        rendered = template.render(
            report_title=self.title,
            report_date=self.date,
            labels=labels_list,
            has_plotly=self._has_plotly,
            plotly_js_version=_plotly_js_version() if self._has_plotly else "",
        )
        html_path.write_text(rendered, encoding="utf-8")

        json_payload = {
            "title": self.title,
            "date": self.date,
            "labels": json.loads(json.dumps(labels_list, default=str)),
        }
        json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
        return html_path, json_path


def _reserve_room_for_labels(layout: dict[str, Any]) -> None:
    """Grow the margins to fit the labels, and keep those of both axes apart where they meet."""
    for name in [key for key in layout if key.startswith(("xaxis", "yaxis"))] or ["xaxis", "yaxis"]:
        axis = layout.setdefault(name, {})
        if axis.get("visible", True):
            axis.update(automargin=True, ticks="outside", ticklen=8, tickcolor="rgba(0,0,0,0)")
            if axis.get("title"):
                axis["title"]["standoff"] = 14


def merge_reports(
    report_paths: list[str | Path],
    *,
    output_dir: str | Path = "merged_reports",
    templates_dir: str | Path | None = None,
) -> Path:
    """Merge standalone HTML reports into a sandboxed unified viewer."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, str]] = []

    for raw_path in report_paths:
        path = Path(raw_path)
        if not path.exists():
            raise StepExecutionError(
                code="YAM-RUN-005",
                origin=str(path),
                cause=f"Report file not found: {path}",
            )
        html = path.read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "html.parser")
        head_styles = "".join(str(s) for s in soup.head.find_all("style")) if soup.head else ""
        body = soup.find("body")
        if body is not None:
            content = (
                '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8" />'
                f"{head_styles}</head>{body}</html>"
            )
        elif html.lstrip().lower().startswith("<!doctype"):
            content = html
        else:
            content = (
                '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8" />'
                f"{head_styles}</head><body>{html}</body></html>"
            )
        h1 = soup.find("h1")
        h1_text = h1.get_text() if h1 else ""
        if "Preprocessing" in h1_text:
            report_type = "Preprocessing"
        elif "Classification" in h1_text:
            report_type = "Classification"
        elif "Topic" in h1_text:
            report_type = "Topic modeling"
        elif "Wordcloud" in h1_text:
            report_type = "Wordclouds"
        elif "Comparison" in h1_text:
            report_type = "Comparison"
        elif "LLM Prompt Benchmark" in h1_text:
            report_type = "LLM benchmark"
        elif "LLM" in h1_text:
            report_type = "LLM fine-tuning"
        elif "Benchmark" in h1_text:
            report_type = "Benchmark"
        elif "RAG" in h1_text:
            report_type = "RAG evaluation"
        else:
            report_type = ""
        reports.append(
            {
                "title": path.stem,
                "content": content,
                "report_type": report_type,
            }
        )

    t_dir = Path(templates_dir) if templates_dir else _default_templates_dir()
    env = _make_jinja_env(t_dir)
    template = env.get_template("merged_report.html.j2")
    rendered = template.render(reports=reports)
    out_path = out_dir / f"merged_report_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}.html"
    out_path.write_text(rendered, encoding="utf-8")
    return out_path
