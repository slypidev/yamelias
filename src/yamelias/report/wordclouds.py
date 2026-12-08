"""Configurable corpus-wide and per-label wordcloud artifact generation and safe HTML widgets."""

from __future__ import annotations

import base64
import html
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from yamelias.core.config import WordcloudConfig
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.manifest import sha256_file

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_TOKEN_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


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


def _render_wordcloud_png(
    frequencies: Counter[str],
    *,
    config: WordcloudConfig,
    output_file: Path,
    random_state: int,
) -> None:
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
        wc.generate_from_frequencies(dict(frequencies))
        wc.to_file(str(output_file))
    except Exception as exc:
        raise StepExecutionError(
            code="YAM-RUN-008",
            origin="wordclouds",
            cause=f"Failed to render wordcloud PNG: {exc}",
            hint="Verify wordclouds.colormap and wordclouds.background_color are valid matplotlib/PIL values.",
        ) from exc


def generate_wordclouds(
    df: pd.DataFrame,
    config: WordcloudConfig,
    *,
    output_dir: str | Path,
    random_state: int = 42,
) -> list[WordcloudArtifact]:
    """Generate corpus-wide and/or per-label wordcloud PNGs under ``output_dir``."""
    if config.text_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=f"wordclouds.{config.text_column}",
            cause=f"Text column '{config.text_column}' not found in corpus.",
        )

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    artifacts: list[WordcloudArtifact] = []
    used_slugs: set[str] = set()

    def _unique_slug(base: str) -> str:
        slug = _safe_slug(base)
        candidate = slug
        idx = 2
        while candidate in used_slugs:
            candidate = f"{slug}_{idx}"
            idx += 1
        used_slugs.add(candidate)
        return candidate

    targets: list[tuple[str, str, list[str]]] = []
    if config.corpus_wide:
        all_texts = df[config.text_column].dropna().astype(str).tolist()
        targets.append(("corpus", "All Corpus", all_texts))

    if config.per_label:
        if config.label_column not in df.columns:
            raise DataError(
                code="YAM-DAT-003",
                origin=f"wordclouds.{config.label_column}",
                cause=f"Label column '{config.label_column}' not found for per-label wordclouds.",
            )
        for label_val, group in df.groupby(config.label_column, sort=True):
            lbl_str = str(label_val)
            slug = _unique_slug(f"label_{lbl_str}")
            texts = group[config.text_column].dropna().astype(str).tolist()
            targets.append((slug, lbl_str, texts))

    for slug, display_label, texts in targets:
        freqs = _compute_frequencies(texts)
        if not freqs:
            continue
        out_file = (out_root / f"wordcloud_{slug}.png").resolve()
        if out_file.parent != out_root:
            raise StepExecutionError(
                code="YAM-RUN-008",
                origin="wordclouds",
                cause=f"Refusing to write wordcloud outside output directory: {out_file}",
            )
        _render_wordcloud_png(
            freqs,
            config=config,
            output_file=out_file,
            random_state=random_state,
        )
        artifacts.append(
            WordcloudArtifact(
                name=slug,
                label=display_label,
                image_path=out_file,
                sha256=sha256_file(out_file),
                top_terms=freqs.most_common(10),
            )
        )

    return artifacts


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
