"""Hardware detection, low-overhead stage telemetry, and standalone speed probes."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

_LOGGER = logging.getLogger(__name__)

DevicePreference = Literal["auto", "cpu", "cuda"]


@dataclass
class HardwareInfo:
    platform: str
    python_version: str
    cpu_model: str
    cpu_logical_cores: int
    ram_total_gb: float | None
    gpu_available: bool
    gpu_name: str | None
    gpu_vram_gb: float | None
    cuda_version: str | None
    torch_cuda_available: bool
    xgboost_cuda_available: bool
    requested_device: str
    resolved_device: str
    device_fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageBenchmark:
    stage: str
    wall_seconds: float = 0.0
    docs_processed: int = 0
    corpus_tokens: int = 0
    docs_per_sec: float | None = None
    corpus_tokens_per_sec: float | None = None
    rss_mb: float | None = None
    peak_vram_mb: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def finalize_rates(self, raw_elapsed: float | None = None) -> None:
        denom = raw_elapsed if raw_elapsed is not None else self.wall_seconds
        if denom > 0:
            effective = max(denom, 1e-6)
            if self.docs_processed > 0:
                self.docs_per_sec = round(self.docs_processed / effective, 2)
            if self.corpus_tokens > 0:
                self.corpus_tokens_per_sec = round(self.corpus_tokens / effective, 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_cpu_model() -> str:
    proc = (platform.processor() or "").strip()
    if proc and proc.lower() not in {"x86_64", "amd64", "arm64", "aarch64"}:
        return proc
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        _, _, val = line.partition(":")
                        cleaned = val.strip()
                        if cleaned:
                            return cleaned
        except OSError:
            pass
    return proc or platform.machine() or "unknown"


def _read_total_ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass

    if platform.system() == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return round(int(parts[1]) / (1024**2), 2)
        except Exception:
            pass
    elif platform.system() == "Windows":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    return None


def current_rss_mb() -> float | None:
    """Return current process resident set size (MB) with near-zero overhead."""
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        pass

    if platform.system() == "Linux":
        try:
            with open("/proc/self/status", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return round(int(parts[1]) / 1024.0, 2)
        except Exception:
            pass
    elif platform.system() == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return round(counters.WorkingSetSize / (1024**2), 2)
        except Exception:
            pass
    return None


def _detect_torch_cuda() -> tuple[bool, str | None, float | None, str | None]:
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            vram_gb = round(props.total_memory / (1024**3), 2)
            cuda_ver = getattr(torch.version, "cuda", None)
            return True, str(props.name), vram_gb, str(cuda_ver) if cuda_ver else None
    except Exception:
        pass
    return False, None, None, None


def _detect_nvidia_smi_gpu() -> tuple[bool, str | None, float | None]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            gpu_name = parts[0] if parts else "NVIDIA GPU"
            vram_gb = None
            if len(parts) >= 2:
                try:
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
                except ValueError:
                    vram_gb = None
            return True, gpu_name, vram_gb
    except Exception:
        pass
    return False, None, None


def _detect_xgboost_cuda(gpu_avail: bool) -> bool:
    if not gpu_avail:
        return False
    try:
        import xgboost

        info = xgboost.build_info()
        return bool(info.get("USE_CUDA", False))
    except Exception:
        return False


def _detect_gpu() -> tuple[bool, str | None, float | None, str | None, bool, bool]:
    """Return (gpu_avail, gpu_name, vram_gb, cuda_ver, torch_cuda_avail, xgb_cuda_avail)."""
    torch_cuda, gpu_name, gpu_vram, cuda_ver = _detect_torch_cuda()
    if torch_cuda:
        xgb_cuda = _detect_xgboost_cuda(True)
        return True, gpu_name, gpu_vram, cuda_ver, True, xgb_cuda

    smi_avail, smi_name, smi_vram = _detect_nvidia_smi_gpu()
    if smi_avail:
        xgb_cuda = _detect_xgboost_cuda(True)
        return True, smi_name, smi_vram, None, False, xgb_cuda

    return False, None, None, None, False, False


def peak_cuda_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except Exception:
        pass
    return None


def _reset_cuda_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def cuda_native_bf16_supported(torch_mod: Any) -> bool:
    """Return True only when the active CUDA GPU natively supports bfloat16 (compute capability >= 8.0).

    PyTorch >= 2.3 defaults ``torch.cuda.is_bf16_supported()`` to ``including_emulation=True``,
    which returns True on Turing GPUs (e.g. Colab T4, sm_75) that lack native BF16 tensor cores.
    """
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return False
    try:
        if hasattr(cuda, "is_available") and not cuda.is_available():
            return False
        if hasattr(cuda, "get_device_capability"):
            cap = cuda.get_device_capability()
            if isinstance(cap, (tuple, list)) and len(cap) >= 1 and int(cap[0]) < 8:
                return False
        if hasattr(cuda, "is_bf16_supported"):
            try:
                return bool(cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                return bool(cuda.is_bf16_supported())
    except Exception:
        return False
    return False


def detect_hardware(
    requested_device: DevicePreference = "auto",
    *,
    probe_gpu: bool = True,
) -> HardwareInfo:
    """Capture a hardware fingerprint and resolve active compute device safely."""
    if probe_gpu:
        gpu_avail, gpu_name, gpu_vram, cuda_ver, torch_cuda, xgb_cuda = _detect_gpu()
    else:
        gpu_avail, gpu_name, gpu_vram, cuda_ver, torch_cuda, xgb_cuda = (
            False,
            None,
            None,
            None,
            False,
            False,
        )

    any_cuda_runtime = torch_cuda or xgb_cuda
    fallback_reason: str | None = None

    if requested_device == "cpu":
        resolved = "cpu"
    elif requested_device == "cuda":
        if any_cuda_runtime:
            resolved = "cuda"
            if not torch_cuda:
                fallback_reason = (
                    "GPU detected (XGBoost CUDA available), but PyTorch CUDA is unavailable; "
                    "PyTorch/SentenceTransformer stages will run on CPU."
                )
        else:
            resolved = "cpu"
            fallback_reason = (
                "CUDA requested but no CUDA-enabled runtime (PyTorch/XGBoost) was detected; "
                "falling back to CPU."
            )
            _LOGGER.warning("%s", fallback_reason)
    else:
        resolved = "cuda" if any_cuda_runtime else "cpu"

    return HardwareInfo(
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        python_version=platform.python_version(),
        cpu_model=_read_cpu_model(),
        cpu_logical_cores=os.cpu_count() or 1,
        ram_total_gb=_read_total_ram_gb(),
        gpu_available=gpu_avail,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram,
        cuda_version=cuda_ver,
        torch_cuda_available=torch_cuda,
        xgboost_cuda_available=xgb_cuda,
        requested_device=requested_device,
        resolved_device=resolved,
        device_fallback_reason=fallback_reason,
    )


def resolve_backend_device(
    requested_device: DevicePreference,
    *,
    backend: Literal["torch", "xgboost"],
    hardware: HardwareInfo | None = None,
) -> str:
    """Resolve safe device ('cuda' or 'cpu') for a specific ML backend."""
    if requested_device == "cpu":
        return "cpu"
    hw = hardware or detect_hardware(requested_device)
    if backend == "torch":
        return "cuda" if hw.torch_cuda_available else "cpu"
    if backend == "xgboost":
        return "cuda" if hw.xgboost_cuda_available else "cpu"
    return "cpu"


def count_corpus_tokens(texts: Iterable[Any]) -> int:
    """Count whitespace-delimited corpus tokens (distinct from LLM subword decode tokens)."""
    total = 0
    for item in texts:
        if item is None:
            continue
        if isinstance(item, float) and item != item:
            continue
        total += len(str(item).split())
    return total


class _PeakRssSampler:
    """Poll process RSS in the background so transient mid-stage spikes are captured."""

    def __init__(self, interval_seconds: float = 0.02) -> None:
        self._interval = interval_seconds
        self._stop = threading.Event()
        self.peak_mb: float | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        rss = current_rss_mb()
        if rss is not None and (self.peak_mb is None or rss > self.peak_mb):
            self.peak_mb = rss

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._sample()
        return self.peak_mb


class RunBenchmarkTracker:
    """Track per-stage timing, corpus throughput, RSS, and optional GPU VRAM."""

    def __init__(
        self,
        *,
        run_id: str,
        requested_device: DevicePreference = "auto",
        n_jobs: int = 1,
        hardware: HardwareInfo | None = None,
    ) -> None:
        self.run_id = run_id
        self.n_jobs = int(n_jobs)
        self.hardware = hardware or detect_hardware(requested_device)
        self._run_t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.stages: list[StageBenchmark] = []
        self.model_speeds: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def track(
        self,
        stage: str,
        *,
        docs: int = 0,
        corpus_tokens: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> Iterator[StageBenchmark]:
        record = StageBenchmark(
            stage=stage,
            docs_processed=int(docs),
            corpus_tokens=int(corpus_tokens),
            extra=dict(extra or {}),
        )
        if self.hardware.torch_cuda_available and self.hardware.resolved_device == "cuda":
            _reset_cuda_peak_memory()
        sampler = _PeakRssSampler()
        sampler.start()
        t0 = time.perf_counter()
        try:
            yield record
        finally:
            raw_elapsed = time.perf_counter() - t0
            record.wall_seconds = round(raw_elapsed, 4)
            record.finalize_rates(raw_elapsed)
            record.rss_mb = sampler.stop()
            if self.hardware.torch_cuda_available and self.hardware.resolved_device == "cuda":
                record.peak_vram_mb = peak_cuda_vram_mb()
            with self._lock:
                self.stages.append(record)

    def set_model_speeds(self, rows: list[dict[str, Any]]) -> None:
        with self._lock:
            self.model_speeds = list(rows)

    def to_dict(self) -> dict[str, Any]:
        total_wall = round(time.perf_counter() - self._run_t0, 4)
        peak_rss = max((s.rss_mb for s in self.stages if s.rss_mb is not None), default=current_rss_mb())
        peak_vram = max((s.peak_vram_mb for s in self.stages if s.peak_vram_mb is not None), default=None)
        peak_tok_s = max(
            (s.corpus_tokens_per_sec for s in self.stages if s.corpus_tokens_per_sec is not None),
            default=None,
        )
        return {
            "run_id": self.run_id,
            "n_jobs": self.n_jobs,
            "total_wall_seconds": total_wall,
            "peak_rss_mb": peak_rss,
            "peak_vram_mb": peak_vram,
            "peak_corpus_tokens_per_sec": peak_tok_s,
            "token_metric_note": (
                "Classical NLP stages report whitespace corpus tokens/s; "
                "subword LLM decode tokens/s are reported separately when LLM stages run."
            ),
            "hardware": self.hardware.to_dict(),
            "stages": [s.to_dict() for s in self.stages],
            "model_speeds": list(self.model_speeds),
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    def render_report(self, output_dir: str | Path) -> tuple[Path, Path]:
        from yamelias.report.charts import build_benchmark_stage_chart
        from yamelias.report.engine import ReportEngine

        payload = self.to_dict()
        hw = payload["hardware"]
        rep = ReportEngine(title="Hardware & Speed Benchmark Report", output_dir=output_dir)

        rep.add_label("Performance Summary", hide_label_badge=True)
        rep.add_section(
            "Performance Summary",
            "Headline Telemetry",
            description=payload["token_metric_note"],
        )
        compute_label = (
            f"CUDA ({hw['gpu_name']})" if hw["resolved_device"] == "cuda" and hw["gpu_name"]
            else f"CPU ({hw['cpu_logical_cores']} cores)"
        )
        peak_tok_val = (
            f"{payload['peak_corpus_tokens_per_sec']:,.0f} tok/s"
            if payload["peak_corpus_tokens_per_sec"] is not None
            else "n/a"
        )
        peak_ram_val = f"{payload['peak_rss_mb']:.1f} MB" if payload["peak_rss_mb"] is not None else "n/a"
        metrics = [
            {"label": "Total Wall Time", "value": f"{payload['total_wall_seconds']:.2f}s"},
            {"label": "Active Compute", "value": compute_label, "delta": f"n_jobs={payload['n_jobs']}"},
            {"label": "Peak Corpus Throughput", "value": peak_tok_val},
            {"label": "Peak Process RSS", "value": peak_ram_val},
        ]
        if payload["peak_vram_mb"] is not None:
            metrics.append({"label": "Peak GPU VRAM", "value": f"{payload['peak_vram_mb']:.1f} MB"})
        rep.add_metrics("Performance Summary", "Headline Telemetry", metrics)

        if hw.get("device_fallback_reason"):
            rep.add_text("Performance Summary", "Headline Telemetry", f"Device notice: {hw['device_fallback_reason']}")

        if payload["stages"]:
            rep.add_section("Performance Summary", "Stage Timing & Throughput")
            rep.add_plotly(
                "Performance Summary",
                "Stage Timing & Throughput",
                build_benchmark_stage_chart(payload["stages"]),
                height=380,
            )
            stage_rows = [
                {
                    "stage": s["stage"],
                    "wall_seconds": s["wall_seconds"],
                    "docs_processed": s["docs_processed"],
                    "docs_per_sec": s["docs_per_sec"] if s["docs_per_sec"] is not None else "—",
                    "corpus_tokens": s["corpus_tokens"],
                    "corpus_tokens_per_sec": (
                        s["corpus_tokens_per_sec"] if s["corpus_tokens_per_sec"] is not None else "—"
                    ),
                    "rss_mb": s["rss_mb"] if s["rss_mb"] is not None else "—",
                    "peak_vram_mb": s["peak_vram_mb"] if s["peak_vram_mb"] is not None else "—",
                }
                for s in payload["stages"]
            ]
            rep.add_table(
                "Performance Summary",
                "Stage Timing & Throughput",
                columns=[
                    "stage",
                    "wall_seconds",
                    "docs_processed",
                    "docs_per_sec",
                    "corpus_tokens",
                    "corpus_tokens_per_sec",
                    "rss_mb",
                    "peak_vram_mb",
                ],
                rows=stage_rows,
            )

        if payload["model_speeds"]:
            rep.add_section("Performance Summary", "Classification Inference Speed & Footprint")
            rep.add_table(
                "Performance Summary",
                "Classification Inference Speed & Footprint",
                columns=[
                    "pipeline",
                    "fit_seconds",
                    "predict_seconds",
                    "predict_docs_per_sec",
                    "predict_ms_per_doc",
                    "model_size_mb",
                ],
                rows=payload["model_speeds"],
            )

        rep.add_section("Performance Summary", "Hardware Profile", collapsed=True)
        rep.add_table(
            "Performance Summary",
            "Hardware Profile",
            columns=["property", "value"],
            rows=[
                {"property": "platform", "value": hw["platform"]},
                {"property": "python_version", "value": hw["python_version"]},
                {"property": "cpu_model", "value": hw["cpu_model"]},
                {"property": "cpu_logical_cores", "value": str(hw["cpu_logical_cores"])},
                {"property": "ram_total_gb", "value": str(hw["ram_total_gb"]) if hw["ram_total_gb"] is not None else "unknown"},
                {"property": "gpu_available", "value": str(hw["gpu_available"])},
                {"property": "gpu_name", "value": hw["gpu_name"] or "none"},
                {"property": "gpu_vram_gb", "value": str(hw["gpu_vram_gb"]) if hw["gpu_vram_gb"] is not None else "none"},
                {"property": "cuda_version", "value": hw["cuda_version"] or "none"},
                {"property": "torch_cuda_available", "value": str(hw["torch_cuda_available"])},
                {"property": "xgboost_cuda_available", "value": str(hw["xgboost_cuda_available"])},
                {"property": "requested_device", "value": hw["requested_device"]},
                {"property": "resolved_device", "value": hw["resolved_device"]},
                {"property": "n_jobs", "value": str(payload["n_jobs"])},
            ],
        )
        return rep.render()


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

    from yamelias.core.config import DatasetCleaningConfig
    from yamelias.preprocessing.transforms import clean_text_pipeline

    requested_n_docs = int(n_docs)
    n_docs = max(40, requested_n_docs)
    if requested_n_docs < 40:
        _LOGGER.warning("benchmark probe --n-docs=%d clamped to minimum 40.", requested_n_docs)
    tracker = RunBenchmarkTracker(
        run_id="hardware_probe",
        requested_device=requested_device,
        n_jobs=n_jobs,
    )

    sample_texts = [
        (
            f"Breaking clinical report #{i}: Hospital researchers published peer-reviewed vaccine "
            f"efficacy findings at https://example.org/study/{i} with solid statistical evidence."
            if i % 2 == 0
            else f"Viral rumor #{i}!! Secret miracle potion cures everything overnight, share now "
            f"before it gets deleted @user{i} #breaking https://t.co/fake{i}"
        )
        for i in range(n_docs)
    ]
    labels = [i % 2 for i in range(n_docs)]
    clean_cfg = DatasetCleaningConfig(
        filter_language=True,
        remove_stopwords=True,
        preserve_emojis=True,
        fix_contractions=False,
    )

    raw_tokens = count_corpus_tokens(sample_texts)
    with tracker.track("probe_text_cleaning", docs=n_docs, corpus_tokens=raw_tokens):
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
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
        X = vec.fit_transform(cleaned)

    split_idx = int(n_docs * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train = labels[:split_idx]
    with tracker.track("probe_linear_fit_predict", docs=n_docs, corpus_tokens=clean_tokens) as rec:
        clf = LogisticRegression(max_iter=200, random_state=42)
        t_fit = time.perf_counter()
        clf.fit(X_train, y_train)
        fit_s = time.perf_counter() - t_fit
        t_pred = time.perf_counter()
        _ = clf.predict(X_test)
        pred_s = max(time.perf_counter() - t_pred, 1e-6)
        n_test = max(1, X_test.shape[0])
        rec.extra = {
            "fit_seconds": round(fit_s, 4),
            "predict_docs_per_sec": round(n_test / pred_s, 2),
            "predict_ms_per_doc": round((pred_s / n_test) * 1000.0, 4),
        }

    if tracker.hardware.resolved_device == "cuda" and tracker.hardware.torch_cuda_available:
        try:
            import torch

            if torch.cuda.is_available():
                with tracker.track("probe_gpu_matmul", docs=1, corpus_tokens=0) as rec:
                    a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
                    b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        _ = a @ b
                    torch.cuda.synchronize()
                    dt = max(time.perf_counter() - t0, 1e-6)
                    flops = 10 * 2 * (2048**3)
                    rec.extra["fp16_tflops"] = round((flops / dt) / 1e12, 2)
        except Exception as exc:
            _LOGGER.warning("GPU matmul probe skipped: %s", exc)

    payload = tracker.to_dict()
    payload["effective_n_docs"] = n_docs
    if requested_n_docs < 40:
        payload["n_docs_clamped_from"] = requested_n_docs
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_p = tracker.write_json(out / "benchmark_probe.json")
        html_p, _ = tracker.render_report(out)
        payload["benchmark_json"] = str(json_p)
        payload["benchmark_report"] = str(html_p)
    return payload
