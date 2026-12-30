"""Prompt formatting and deterministic label parsing for causal LLM classification."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from yamelias.core.language import word_characters


def format_classification_prompt(
    text: str,
    labels: Sequence[str],
    *,
    instruction: str = "Classify the following text into exactly one of the allowed labels.",
) -> str:
    """Format a deterministic zero-boilerplate prompt ending at the Label: completion boundary."""
    allowed = ", ".join(str(lbl) for lbl in labels)
    cleaned_text = str(text or "").strip()
    return (
        f"### Instruction:\n{instruction.strip()}\n"
        f"Allowed labels: [{allowed}]\n\n"
        f"### Text:\n{cleaned_text}\n\n"
        "### Label:\n"
    )


def truncate_text_for_prompt(
    text: str,
    tokenizer: Any,
    labels: Sequence[str],
    *,
    max_length: int,
    instruction: str = "Classify the following text into exactly one of the allowed labels.",
    reserve_tokens: int = 8,
) -> str:
    """Truncate ONLY the document body so the ``### Label:`` suffix is never cut off."""
    empty_prompt = format_classification_prompt("", labels, instruction=instruction)
    template_tokens = len(tokenizer.encode(empty_prompt, add_special_tokens=True))
    body_budget = max(1, int(max_length) - template_tokens - max(0, int(reserve_tokens)))
    body_ids = tokenizer.encode(str(text or "").strip(), add_special_tokens=False)
    if len(body_ids) <= body_budget:
        return str(text or "").strip()
    return str(tokenizer.decode(body_ids[:body_budget], skip_special_tokens=True)).strip()


def format_sft_example(
    text: str,
    label: str,
    labels: Sequence[str],
    *,
    instruction: str = "Classify the following text into exactly one of the allowed labels.",
) -> tuple[str, str]:
    """Return ``(prompt_prefix, target_completion)`` so SFT loss masks prompt tokens cleanly."""
    prompt = format_classification_prompt(text, labels, instruction=instruction)
    return prompt, f"{str(label).strip()}"


def format_instruction_prompt(
    user_prompt: str,
    *,
    system_prompt: str = "You are a helpful, accurate assistant. Respond concisely and clearly.",
) -> str:
    """Format an instruction/code prompt ending at ``### Response:\\n``."""
    sys_clean = str(system_prompt or "").strip()
    user_clean = str(user_prompt or "").strip()
    if sys_clean:
        return f"### System:\n{sys_clean}\n\n### Prompt:\n{user_clean}\n\n### Response:\n"
    return f"### Prompt:\n{user_clean}\n\n### Response:\n"


def truncate_instruction_prompt(
    user_prompt: str,
    tokenizer: Any,
    *,
    max_length: int,
    system_prompt: str = "You are a helpful, accurate assistant. Respond concisely and clearly.",
    reserve_tokens: int = 32,
) -> str:
    """Truncate ONLY the user prompt body so ``### Response:\\n`` is never lost."""
    empty_prompt = format_instruction_prompt("", system_prompt=system_prompt)
    template_tokens = len(tokenizer.encode(empty_prompt, add_special_tokens=True))
    # Leave a small BPE boundary safety margin so merged tokens never clip the trailing newline.
    body_budget = max(1, int(max_length) - template_tokens - max(0, int(reserve_tokens)) - 4)
    body_ids = tokenizer.encode(str(user_prompt or "").strip(), add_special_tokens=False)
    if len(body_ids) <= body_budget:
        return str(user_prompt or "").strip()
    return str(tokenizer.decode(body_ids[:body_budget], skip_special_tokens=True)).strip()


def format_instruction_sft_example(
    user_prompt: str,
    target_response: str,
    *,
    system_prompt: str = "You are a helpful, accurate assistant. Respond concisely and clearly.",
) -> tuple[str, str]:
    """Return ``(prompt_prefix, target_completion)`` for generative/code instruction SFT."""
    return (
        format_instruction_prompt(user_prompt, system_prompt=system_prompt),
        str(target_response or "").strip(),
    )


def parse_predicted_label(generated_text: str, valid_labels: Sequence[str]) -> str | None:
    """Parse a causal LLM completion into one of ``valid_labels`` or return ``None`` if unparsed.

    Checks exact match on the first non-empty line first, then longest word-boundary match
    (case-insensitive) so labels like ``real`` vs ``partially_real`` do not collide.
    """
    if not valid_labels:
        return None
    raw = str(generated_text or "").strip()
    if not raw:
        return None

    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    norm_map = {str(lbl).strip().lower(): str(lbl) for lbl in valid_labels}

    # 1. Exact match on first line (stripping trailing punctuation/quotes).
    cleaned_first = first_line.strip(" \"'`.,:;!?[]()")
    if cleaned_first.lower() in norm_map:
        return norm_map[cleaned_first.lower()]

    # 2. Longest word-boundary match in the first line, then full completion.
    letter = f"[{word_characters()}]"
    ordered = sorted(valid_labels, key=lambda s: (-len(str(s)), str(s)))
    for scope in (first_line, raw):
        for lbl in ordered:
            pattern = re.compile(rf"(?<!{letter}){re.escape(str(lbl))}(?!{letter})", re.IGNORECASE)
            if pattern.search(scope):
                return str(lbl)
    return None
