"""Synthetic CPU/GPU NLP hardware benchmark probe (CLI-level orchestrator)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from yamelias.core.benchmark import DevicePreference, RunBenchmarkTracker, count_corpus_tokens
from yamelias.core.config import DatasetCleaningConfig
from yamelias.preprocessing.transforms import clean_text_pipeline
from yamelias.report.benchmark import render_benchmark_report

_LOGGER = logging.getLogger(__name__)


def _sample_probe_texts(n_docs: int) -> tuple[list[str], list[int]]:
    texts = [
        (
            f"Breaking clinical report #{i}: Hospital researchers published peer-reviewed vaccine "
            f"efficacy findings at https://example.org/study/{i} with solid statistical evidence."
            if i % 2 == 0
            else f"Viral rumor #{i}!! Secret miracle potion cures everything overnight, share now "
            f"before it gets deleted @user{i} #breaking https://t.co/fake{i}"
        )
        for i in range(n_docs)
    ]
    return texts, [i % 2 for i in range(n_docs)]


def _probe_gpu_matmul(tracker: RunBenchmarkTracker) -> None:
    if tracker.hardware.resolved_device != "cuda" or not tracker.hardware.torch_cuda_available:
        return
    try:
        import torch

        if not torch.cuda.is_available():
            return
        with tracker.track("probe_gpu_matmul", docs=1, corpus_tokens=0) as rec:
            a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
            b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                _ = a @ b
            torch.cuda.synchronize()
            dt = max(time.perf_counter() - t0, 1e-6)
            rec.extra["fp16_tflops"] = round((10 * 2 * (2048**3) / dt) / 1e12, 2)
    except Exception as exc:
        _LOGGER.warning("GPU matmul probe skipped: %s", exc)


def run_hardware_benchmark_probe(
    *,
    n_docs: int = 1000,
    requested_device: DevicePreference = "auto",
    n_jobs: int = 1,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a fast, deterministic synthetic hardware probe for CPU/GPU NLP throughput."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    requested_n_docs = int(n_docs)
    n_docs = max(40, requested_n_docs)
    if requested_n_docs < 40:
        _LOGGER.warning("benchmark probe --n-docs=%d clamped to minimum 40.", requested_n_docs)
    tracker = RunBenchmarkTracker(run_id="hardware_probe", requested_device=requested_device, n_jobs=n_jobs)
    sample_texts, labels = _sample_probe_texts(n_docs)
    clean_cfg = DatasetCleaningConfig(
        filter_language=True,
        remove_stopwords=True,
        preserve_emojis=True,
        fix_contractions=False,
    )

    with tracker.track("probe_text_cleaning", docs=n_docs, corpus_tokens=count_corpus_tokens(sample_texts)):
        cleaned = [
            clean_text_pipeline(
                txt,
                clean_cfg,
                base_stopwords={"the", "at", "with", "it", "now", "gets"},
                detect_language=False,
            )
            for txt in sample_texts
        ]

    clean_tokens = count_corpus_tokens(cleaned)
    with tracker.track("probe_tfidf_vectorization", docs=n_docs, corpus_tokens=clean_tokens):
        X = TfidfVectorizer(ngram_range=(1, 2), max_features=10000).fit_transform(cleaned)

    split_idx = int(n_docs * 0.8)
    with tracker.track("probe_linear_fit_predict", docs=n_docs, corpus_tokens=clean_tokens) as rec:
        clf = LogisticRegression(max_iter=200, random_state=42)
        t_fit = time.perf_counter()
        clf.fit(X[:split_idx], labels[:split_idx])
        fit_s = time.perf_counter() - t_fit
        t_pred = time.perf_counter()
        _ = clf.predict(X[split_idx:])
        pred_s = max(time.perf_counter() - t_pred, 1e-6)
        n_test = max(1, X[split_idx:].shape[0])
        rec.extra = {
            "fit_seconds": round(fit_s, 4),
            "predict_docs_per_sec": round(n_test / pred_s, 2),
            "predict_ms_per_doc": round((pred_s / n_test) * 1000.0, 4),
        }

    _probe_gpu_matmul(tracker)
    payload = tracker.to_dict()
    payload["effective_n_docs"] = n_docs
    if requested_n_docs < 40:
        payload["n_docs_clamped_from"] = requested_n_docs
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload["benchmark_json"] = str(tracker.write_json(out / "benchmark_probe.json"))
        payload["benchmark_report"] = str(render_benchmark_report(tracker, out)[0])
    return payload
