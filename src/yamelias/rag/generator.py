"""Answer generation backends for yamelias RAG (extractive, local HF, OpenAI-compatible API)."""

from __future__ import annotations

import gc
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

from yamelias.core.benchmark import (
    cuda_native_bf16_supported,
    detect_hardware,
    resolve_backend_device,
)
from yamelias.core.config import RAGGeneratorConfig
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.rag.store import RetrievedChunk, tokenize_for_retrieval

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_RE = re.compile(r"\[(\d+)\]")

DeviceMode = Literal["auto", "cpu", "cuda"]
GenerateFn = Callable[[str, list[RetrievedChunk], RAGGeneratorConfig], "GenerationOutput | str"]


@dataclass(frozen=True)
class GenerationOutput:
    answer: str
    citations: list[int]
    latency_ms: float
    prompt_tokens: int
    output_tokens: int
    decode_tokens_per_sec: float | None
    backend: str
    model_name: str


def extract_citations(answer: str, max_index: int) -> list[int]:
    """Extract sorted unique valid 1-based citation numbers ``[1]``, ``[2]`` from an answer."""
    found: set[int] = set()
    for match in _CITATION_RE.findall(answer):
        idx = int(match)
        if 1 <= idx <= max_index:
            found.add(idx)
    return sorted(found)


def build_rag_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    system_prompt: str,
    max_context_chars: int = 4000,
) -> tuple[str, str]:
    """Build ``(system_message, user_message)`` while bounding ONLY the context so the question survives."""
    context_blocks: list[str] = []
    used_chars = 0

    for idx, hit in enumerate(chunks, start=1):
        header = f"[{idx}] (doc_id={hit.chunk.doc_id}"
        if hit.chunk.title:
            header += f", title={hit.chunk.title[:80]}"
        header += ")\n"
        body = hit.chunk.text.strip()
        block = f"{header}{body}"
        remaining = max_context_chars - used_chars
        if remaining <= len(header) + 16:
            break
        if len(block) > remaining:
            block = block[: max(len(header) + 12, remaining - 3)].rstrip() + "..."
        context_blocks.append(block)
        used_chars += len(block) + 2

    context_str = "\n\n".join(context_blocks) if context_blocks else "(No relevant context retrieved.)"
    user_message = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )
    return system_prompt.strip(), user_message


def _generate_extractive(
    question: str,
    chunks: list[RetrievedChunk],
    cfg: RAGGeneratorConfig,
) -> GenerationOutput:
    t0 = time.perf_counter()
    if not chunks:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationOutput(
            answer="No relevant context was retrieved to answer this question.",
            citations=[],
            latency_ms=round(elapsed_ms, 3),
            prompt_tokens=len(question.split()),
            output_tokens=10,
            decode_tokens_per_sec=None,
            backend="extractive",
            model_name="extractive_sentence_ranker",
        )

    q_terms = set(tokenize_for_retrieval(question))
    scored_sentences: list[tuple[float, int, str]] = []

    for rank_idx, hit in enumerate(chunks, start=1):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(hit.chunk.text) if len(s.strip()) >= 12]
        if not sentences:
            sentences = [hit.chunk.text.strip()]
        for sent in sentences:
            s_terms = set(tokenize_for_retrieval(sent))
            overlap = len(q_terms & s_terms) / max(1, len(q_terms)) if q_terms else 0.0
            rank_bonus = 1.0 / (rank_idx + 1.0)
            score = overlap * 2.0 + max(0.0, float(hit.score)) * 0.5 + rank_bonus * 0.25
            scored_sentences.append((score, rank_idx, sent))

    scored_sentences.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, str]] = []
    seen_norm: set[str] = set()
    budget_words = max(24, min(cfg.max_new_tokens, 140))
    used_words = 0

    for _, c_idx, sent in scored_sentences:
        norm = sent.lower()
        if norm in seen_norm:
            continue
        w_cnt = len(sent.split())
        if chosen and used_words + w_cnt > budget_words:
            continue
        seen_norm.add(norm)
        chosen.append((c_idx, sent))
        used_words += w_cnt
        if len(chosen) >= 3:
            break

    if not chosen:
        chosen = [(1, chunks[0].chunk.text.strip()[:280])]

    answer = " ".join(f"{sent} [{c_idx}]" for c_idx, sent in chosen)
    elapsed_sec = max(1e-6, time.perf_counter() - t0)
    out_tokens = len(answer.split())
    _, user_prompt = build_rag_prompt(
        question,
        chunks,
        system_prompt=cfg.system_prompt,
        max_context_chars=cfg.max_context_chars,
    )
    return GenerationOutput(
        answer=answer,
        citations=extract_citations(answer, len(chunks)),
        latency_ms=round(elapsed_sec * 1000.0, 3),
        prompt_tokens=len(user_prompt.split()),
        output_tokens=out_tokens,
        decode_tokens_per_sec=round(out_tokens / elapsed_sec, 2),
        backend="extractive",
        model_name="extractive_sentence_ranker",
    )


def _generate_openai_compatible(
    question: str,
    chunks: list[RetrievedChunk],
    cfg: RAGGeneratorConfig,
) -> GenerationOutput:
    url_base = (cfg.api_base_url or "").strip().rstrip("/")
    parsed = urlparse(url_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(
            code="YAM-CFG-001",
            origin="rag.generator.api_base_url",
            cause="Invalid api_base_url for openai_compatible RAG generator.",
            hint="Use a full 'https://...' or 'http://...' base URL.",
        )

    headers: dict[str, str] = {"Content-Type": "application/json"}
    auth_header: str | None = None
    if cfg.api_key_env:
        api_key = os.environ.get(cfg.api_key_env, "").strip()
        if not api_key:
            raise ConfigError(
                code="YAM-CFG-002",
                origin="rag.generator.api_key_env",
                cause=f"Required API key environment variable '{cfg.api_key_env}' is not set.",
                hint=f"Export '{cfg.api_key_env}' before running the RAG stage.",
            )
        auth_header = f"Bearer {api_key}"

    system_msg, user_msg = build_rag_prompt(
        question,
        chunks,
        system_prompt=cfg.system_prompt,
        max_context_chars=cfg.max_context_chars,
    )
    payload = {
        "model": cfg.model_name,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": int(cfg.max_new_tokens),
        "temperature": float(cfg.temperature),
    }
    endpoint = f"{url_base}/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    if auth_header is not None:
        # Unredirected header ensures urllib never leaks the Bearer token across HTTP redirects.
        req.add_unredirected_header("Authorization", auth_header)

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=float(cfg.timeout_seconds)) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise StepExecutionError(
            code="YAM-RUN-014",
            origin="rag.generator.openai_compatible",
            cause=f"RAG API endpoint returned HTTP {exc.code} ({exc.reason}).",
            hint="Verify rag.generator.api_base_url, model_name, and environment credentials.",
        ) from None
    except Exception as exc:
        raise StepExecutionError(
            code="YAM-RUN-014",
            origin="rag.generator.openai_compatible",
            cause=f"RAG API request failed: {type(exc).__name__}: {exc}",
            hint="Check network reachability and rag.generator.api_base_url.",
        ) from None

    elapsed_sec = max(1e-6, time.perf_counter() - t0)
    try:
        data = json.loads(raw_body)
        raw_content = data["choices"][0]["message"].get("content")
        if not isinstance(raw_content, str):
            raise ValueError("Missing or non-string message.content in response.")
        answer = raw_content.strip()
    except Exception as exc:
        raise StepExecutionError(
            code="YAM-RUN-014",
            origin="rag.generator.openai_compatible",
            cause=f"Unexpected OpenAI-compatible response payload: {exc}",
        ) from None

    usage = data.get("usage") if isinstance(data, dict) else None
    prompt_tokens = (
        int(usage["prompt_tokens"])
        if isinstance(usage, dict) and usage.get("prompt_tokens") is not None
        else len((system_msg + " " + user_msg).split())
    )
    output_tokens = (
        int(usage["completion_tokens"])
        if isinstance(usage, dict) and usage.get("completion_tokens") is not None
        else len(answer.split())
    )
    return GenerationOutput(
        answer=answer,
        citations=extract_citations(answer, len(chunks)),
        latency_ms=round(elapsed_sec * 1000.0, 3),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        decode_tokens_per_sec=round(output_tokens / elapsed_sec, 2) if output_tokens > 0 else 0.0,
        backend="openai_compatible",
        model_name=cfg.model_name,
    )


class _HFLocalGeneratorCache:
    _cache: dict[tuple[str, str], tuple[Any, Any]] = {}

    @classmethod
    def clear(cls) -> None:
        """Release cached HF models and free CUDA memory to prevent cross-stage OOM."""
        if not cls._cache:
            return
        cls._cache.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @classmethod
    def get(cls, model_name: str, device: str, token: str | None) -> tuple[Any, Any]:
        key = (model_name, device)
        if key in cls._cache:
            return cls._cache[key]
        # Evict any previous cached model before loading a new one so VRAM does not accumulate.
        if cls._cache:
            cls.clear()
        disable_hub_kernels_by_default()
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise StepExecutionError(
                code="YAM-RUN-013",
                origin="rag.generator.hf_local",
                cause="Local HF RAG generation requires 'torch' and 'transformers'.",
                hint="Install with: pip install 'yamelias[llm]'",
            ) from exc

        tok = AutoTokenizer.from_pretrained(model_name, token=token)
        if tok.pad_token is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        if device == "cuda":
            dtype = torch.bfloat16 if cuda_native_bf16_supported(torch) else torch.float16
        else:
            dtype = torch.float32
        ver_str = str(getattr(transformers, "__version__", "4.0"))
        try:
            tf_major = int(ver_str.split(".", 1)[0])
        except ValueError:
            tf_major = 4
        dtype_kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
        model = AutoModelForCausalLM.from_pretrained(model_name, token=token, **dtype_kw)
        model.to(device)
        model.eval()
        cls._cache[key] = (tok, model)
        return tok, model


def _generate_hf_local(
    question: str,
    chunks: list[RetrievedChunk],
    cfg: RAGGeneratorConfig,
    *,
    requested_device: DeviceMode = "auto",
) -> GenerationOutput:
    token: str | None = None
    if cfg.hf_token_env:
        token = os.environ.get(cfg.hf_token_env, "").strip()
        if not token:
            raise ConfigError(
                code="YAM-CFG-002",
                origin="rag.generator.hf_token_env",
                cause=f"Required HF token environment variable '{cfg.hf_token_env}' is not set.",
                hint=f"Export '{cfg.hf_token_env}' before running hf_local RAG generation.",
            )

    hw = detect_hardware(requested_device, probe_gpu=(requested_device != "cpu"))
    device_used = resolve_backend_device(requested_device, backend="torch", hardware=hw)
    tok, model = _HFLocalGeneratorCache.get(cfg.model_name, device_used, token)

    import torch

    max_ctx_chars = cfg.max_context_chars
    model_max = getattr(tok, "model_max_length", None)
    effective_max_new_tokens = int(cfg.max_new_tokens)
    max_prompt_tokens: int | None = None
    if isinstance(model_max, int) and 64 <= model_max <= 1_000_000:
        effective_max_new_tokens = min(effective_max_new_tokens, max(1, model_max // 2))
        max_prompt_tokens = max(32, model_max - effective_max_new_tokens)

    while True:
        system_msg, user_msg = build_rag_prompt(
            question,
            chunks,
            system_prompt=cfg.system_prompt,
            max_context_chars=max_ctx_chars,
        )
        full_prompt = f"{system_msg}\n\n{user_msg}"
        enc = tok(full_prompt, return_tensors="pt", truncation=False)
        prompt_len = int(enc["input_ids"].shape[1])
        if max_prompt_tokens is None or prompt_len <= max_prompt_tokens or max_ctx_chars <= 200:
            if max_prompt_tokens is not None and prompt_len > max_prompt_tokens:
                # Fallback: drop context chunks first so Question + Answer survive.
                _, minimal_user = build_rag_prompt(
                    question,
                    [],
                    system_prompt=cfg.system_prompt,
                    max_context_chars=200,
                )
                enc = tok(
                    f"{system_msg}\n\n{minimal_user}",
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_prompt_tokens,
                )
                prompt_len = int(enc["input_ids"].shape[1])
            break
        max_ctx_chars = max(200, int(max_ctx_chars * 0.7))

    enc = {k: v.to(device_used) for k, v in enc.items()}

    t0 = time.perf_counter()
    with torch.no_grad():
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": effective_max_new_tokens,
            "do_sample": bool(cfg.temperature > 0.0),
            "pad_token_id": tok.pad_token_id,
        }
        if cfg.temperature > 0.0:
            gen_kwargs["temperature"] = float(cfg.temperature)
        out_ids = model.generate(**enc, **gen_kwargs)
    elapsed_sec = max(1e-6, time.perf_counter() - t0)

    new_ids = out_ids[0, prompt_len:]
    pad_id = tok.pad_token_id
    if pad_id is not None:
        out_tokens = int((new_ids != pad_id).sum().item())
    else:
        out_tokens = int(new_ids.numel())
    answer = tok.decode(new_ids, skip_special_tokens=True).strip()
    return GenerationOutput(
        answer=answer,
        citations=extract_citations(answer, len(chunks)),
        latency_ms=round(elapsed_sec * 1000.0, 3),
        prompt_tokens=prompt_len,
        output_tokens=out_tokens,
        decode_tokens_per_sec=round(out_tokens / elapsed_sec, 2) if out_tokens > 0 else 0.0,
        backend="hf_local",
        model_name=cfg.model_name,
    )


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    gen_cfg: RAGGeneratorConfig,
    requested_device: DeviceMode = "auto",
    generate_fn: GenerateFn | None = None,
) -> GenerationOutput:
    """Dispatch RAG answer generation to the configured backend (or injectable ``generate_fn``)."""
    if generate_fn is not None:
        t0 = time.perf_counter()
        raw = generate_fn(question, chunks, gen_cfg)
        if isinstance(raw, GenerationOutput):
            return raw
        elapsed_sec = max(1e-6, time.perf_counter() - t0)
        ans = str(raw).strip()
        out_tokens = len(ans.split())
        return GenerationOutput(
            answer=ans,
            citations=extract_citations(ans, len(chunks)),
            latency_ms=round(elapsed_sec * 1000.0, 3),
            prompt_tokens=len(question.split()),
            output_tokens=out_tokens,
            decode_tokens_per_sec=round(out_tokens / elapsed_sec, 2),
            backend="custom_fn",
            model_name=gen_cfg.model_name,
        )

    if gen_cfg.backend == "extractive":
        return _generate_extractive(question, chunks, gen_cfg)
    if gen_cfg.backend == "openai_compatible":
        return _generate_openai_compatible(question, chunks, gen_cfg)
    return _generate_hf_local(question, chunks, gen_cfg, requested_device=requested_device)
