"""Configurable corpus-wide and per-label wordcloud artifact generation and safe HTML widgets."""

from __future__ import annotations

import base64
import html
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pandas as pd

from yamelias.core.config import WordcloudConfig
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.manifest import sha256_file
from yamelias.core.words import split_words
from yamelias.report.engine import ReportEngine

if TYPE_CHECKING:
    from PIL.Image import Image

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_LOGGER = logging.getLogger(__name__)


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
        counts.update(split_words(text))
    return counts


def _check_font(clouds: list[WordCounts], config: WordcloudConfig) -> None:
    """Explain a font that cannot be read, and warn about words that will not look right."""
    from PIL import features

    if not clouds and config.font_path is None:
        return
    shown = "".join(word for cloud in clouds for word, _ in cloud.frequencies.most_common(config.max_words))
    letters = _font_letters(config.font_path)
    missing = sorted({letter for letter in shown if ord(letter) not in letters})
    if missing:
        _LOGGER.warning(
            "The font of the word clouds does not have %d of their letters, such as '%s': they are drawn as boxes. "
            "Choose a font file of that language with font_path.",
            len(missing),
            "".join(missing[:5]),
        )
    needs_joining = any(
        unicodedata.bidirectional(sign) in ("R", "AL") or unicodedata.category(sign) in ("Mn", "Mc") for sign in shown
    )
    if needs_joining and not features.check("raqm"):
        _LOGGER.warning(
            "Some words need their letters joined or written from right to left, as in Arabic, Hebrew or Hindi. "
            "The Pillow library installed here cannot do it (it has no 'raqm'), so they look wrong in the images. "
            "The counts and the list of top words are right."
        )


def _font_letters(font_path: str | None) -> set[int]:
    from PIL import ImageFont

    try:
        from fontTools.ttLib import TTFont
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-007",
            origin="wordclouds",
            cause="The dependency 'fonttools' is not installed.",
            hint="Install it with: pip install fonttools",
        ) from exc
    file = font_path or _wordcloud_library().FONT_PATH
    try:
        ImageFont.truetype(file)  # it draws the letters, and it notices more damaged files
        with open(file, "rb") as stream, TTFont(stream, fontNumber=0, lazy=True) as font:
            return set(font.getBestCmap() or ())
    except Exception as exc:  # a damaged font can fail in many ways
        raise ConfigError(
            code="YAM-CFG-013",
            origin="wordclouds.font_path",
            cause=f"Cannot read the font '{file}': {exc}",
            hint="Give the path of a .ttf, .otf or .ttc file on this computer.",
        ) from exc


def _wordcloud_library() -> ModuleType:
    try:
        from wordcloud import wordcloud
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-007",
            origin="wordclouds",
            cause="Optional dependency 'wordcloud' is not installed.",
            hint="Install wordcloud support with: pip install wordcloud",
        ) from exc
    return wordcloud


def _draw(frequencies: Counter[str], config: WordcloudConfig, random_state: int) -> Image:
    library = _wordcloud_library()
    try:
        wc = library.WordCloud(
            font_path=config.font_path,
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
    _check_font(clouds, config)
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
    _check_font(clouds, config)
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
