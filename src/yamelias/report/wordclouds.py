"""Configurable corpus-wide and per-label wordcloud artifact generation and safe HTML widgets."""

from __future__ import annotations

import base64
import html
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from yamelias.core.config import WordcloudConfig
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.manifest import sha256_file
from yamelias.report.engine import ReportEngine

if TYPE_CHECKING:
    from PIL.Image import Image

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_TOKEN_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


@dataclass(frozen=True)
class WordCounts:
    name: str
    label: str
    frequencies: Counter[str]


@dataclass(frozen=True)
class WordcloudArtifact:
    name: str
    label: str
    image_path: Path
    sha256: str
    top_terms: list[tuple[str, int]] = field(default_factory=list)


def _safe_slug(raw: str) -> str:
    cleaned = _SLUG_RE.sub("_", str(raw).strip().lower()).strip("_")
    return cleaned[:64] or "label"


def _compute_frequencies(texts: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for tok in _TOKEN_RE.findall(str(text).lower()):
            counts[tok] += 1
    return counts


def _draw(frequencies: Counter[str], config: WordcloudConfig, random_state: int) -> Image:
    try:
        from wordcloud import WordCloud
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-007",
            origin="wordclouds",
            cause="Optional dependency 'wordcloud' is not installed.",
            hint="Install wordcloud support with: pip install wordcloud",
        ) from exc

    try:
        wc = WordCloud(
            width=config.width,
            height=config.height,
            max_words=config.max_words,
            background_color=config.background_color,
            colormap=config.colormap,
            random_state=random_state,
            collocations=False,
        )
        return wc.generate_from_frequencies(dict(frequencies)).to_image()
    except Exception as exc:
        raise StepExecutionError(
            code="YAM-RUN-008",
            origin="wordclouds",
            cause=f"Failed to render wordcloud PNG: {exc}",
            hint="Verify wordclouds.colormap and wordclouds.background_color are valid matplotlib/PIL values.",
        ) from exc


def count_words(df: pd.DataFrame, config: WordcloudConfig) -> list[WordCounts]:
    """Count the words of the whole corpus and of each label. Texts without words are left out."""
    if config.text_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=f"wordclouds.{config.text_column}",
            cause=f"Text column '{config.text_column}' not found in corpus.",
            hint=f"Choose it with text_column. Available columns: {list(df.columns)}.",
        )
    if config.per_label and config.label_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=f"wordclouds.{config.label_column}",
            cause=f"Label column '{config.label_column}' not found for per-label wordclouds.",
            hint=f"Set per_label=false, or choose it with label_column. Available columns: {list(df.columns)}.",
        )

    groups = [("corpus", "All Corpus", df)] if config.corpus_wide else []
    used: set[str] = set()
    for label, group in df.groupby(config.label_column, sort=True) if config.per_label else ():
        slug = name = _safe_slug(f"label_{label}")
        number = 2
        while name in used:
            name, number = f"{slug}_{number}", number + 1
        used.add(name)
        groups.append((name, str(label), group))
    counted = [
        WordCounts(name, label, _compute_frequencies(group[config.text_column].dropna().astype(str).tolist()))
        for name, label, group in groups
    ]
    return [cloud for cloud in counted if cloud.frequencies]


def check_drawing(clouds: list[WordCounts], config: WordcloudConfig, *, random_state: int = 42) -> None:
    """Draw one cloud without saving it, to find wrong colors or a missing library."""
    for cloud in clouds[:1]:
        _draw(cloud.frequencies, config, random_state)


def generate_wordclouds(
    df: pd.DataFrame,
    config: WordcloudConfig,
    *,
    output_dir: str | Path,
    random_state: int = 42,
) -> list[WordcloudArtifact]:
    """Generate corpus-wide and/or per-label wordcloud PNGs under ``output_dir``."""
    clouds = count_words(df, config)
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    artifacts: list[WordcloudArtifact] = []
    for cloud in clouds:
        out_file = (out_root / f"wordcloud_{cloud.name}.png").resolve()
        if out_file.parent != out_root:
            raise StepExecutionError(
                code="YAM-RUN-008",
                origin="wordclouds",
                cause=f"Refusing to write wordcloud outside output directory: {out_file}",
            )
        _draw(cloud.frequencies, config, random_state).save(out_file, optimize=True)
        artifacts.append(
            WordcloudArtifact(
                name=cloud.name,
                label=cloud.label,
                image_path=out_file,
                sha256=sha256_file(out_file),
                top_terms=cloud.frequencies.most_common(10),
            )
        )
    return artifacts


def render_wordclouds_report(artifacts: list[WordcloudArtifact], output_dir: str | Path) -> Path:
    """Write one HTML report with every cloud."""
    report = ReportEngine(title="Wordclouds Report", output_dir=output_dir)
    for artifact in artifacts:
        # A label may be called like the whole corpus, or like another label of a different type.
        title = f"{artifact.label} ({artifact.name})" if artifact.label in report.labels else artifact.label
        report.add_label(title, hide_label_badge=False)
        report.add_section(title, "Wordcloud")
        widget = build_wordcloud_html_widget(artifact)
        report.add_html(title, "Wordcloud", widget, use_iframe=False, trusted=True)
    return report.render()[0]


def build_wordcloud_html_widget(artifact: WordcloudArtifact) -> str:
    """Build an XSS-safe HTML figure embedding a wordcloud PNG as a base64 data URI."""
    encoded = base64.b64encode(artifact.image_path.read_bytes()).decode("ascii")
    safe_label = html.escape(artifact.label, quote=True)
    terms_str = ", ".join(
        f"{html.escape(term, quote=True)} ({count})" for term, count in artifact.top_terms
    )
    return (
        '<figure class="yamelias-wordcloud" style="margin:0;">'
        f'<img src="data:image/png;base64,{encoded}" alt="Wordcloud for {safe_label}" '
        'style="max-width:100%;height:auto;border-radius:8px;display:block;border:1px solid #e2e8f0;" />'
        f'<figcaption style="margin-top:8px;font-size:12px;color:#475569;">'
        f"<strong>{safe_label}</strong>"
        + (f" — Top terms: {terms_str}" if terms_str else "")
        + "</figcaption></figure>"
    )
