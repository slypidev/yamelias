"""Optional LLM fine-tuning (classification + instruction SFT) and Base-vs-Tuned prompt benchmarking."""

from yamelias.llm.benchmark import (
    PromptBenchmarkSummary,
    PromptEvalRecord,
    evaluate_prompt_response,
    extract_python_code,
    load_benchmark_prompts_file,
    render_prompt_benchmark_report,
    run_prompt_benchmark,
    run_standalone_prompt_benchmark,
    verify_python_ast,
)
from yamelias.llm.formatting import (
    format_classification_prompt,
    format_instruction_prompt,
    format_instruction_sft_example,
    format_sft_example,
    parse_predicted_label,
    truncate_instruction_prompt,
    truncate_text_for_prompt,
)
from yamelias.llm.pipeline import LLMRunResult, run_llm_finetuning

__all__ = [
    "LLMRunResult",
    "PromptBenchmarkSummary",
    "PromptEvalRecord",
    "evaluate_prompt_response",
    "extract_python_code",
    "format_classification_prompt",
    "format_instruction_prompt",
    "format_instruction_sft_example",
    "format_sft_example",
    "load_benchmark_prompts_file",
    "parse_predicted_label",
    "render_prompt_benchmark_report",
    "run_llm_finetuning",
    "run_prompt_benchmark",
    "run_standalone_prompt_benchmark",
    "truncate_instruction_prompt",
    "truncate_text_for_prompt",
    "verify_python_ast",
]
