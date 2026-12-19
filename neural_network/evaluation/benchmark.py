"""Deterministic benchmark suite for gating custom Transformer models (Milestone B5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from neural_network.data.dataset import TokenBlockDataset
from neural_network.evaluation.metrics import PerplexityReport, compute_perplexity
from neural_network.inference.sampler import SamplingConfig


@dataclass(frozen=True)
class BenchmarkCase:
    """Single prompt-completion benchmark assertion."""

    name: str
    prompt: str
    expected_substrings: tuple[str, ...]
    max_new_tokens: int = 32


@dataclass(frozen=True)
class BenchmarkCaseResult:
    """Observed output and pass/fail status for one benchmark case."""

    name: str
    prompt: str
    output: str
    passed: bool
    matched_substrings: tuple[str, ...]
    latency_ms: float
    generated_tokens: int


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated evaluation report for a custom Transformer checkpoint."""

    model_name: str
    perplexity: PerplexityReport | None
    pass_rate: float
    passed_cases: int
    total_cases: int
    avg_tokens_per_second: float
    cases: tuple[BenchmarkCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_benchmark(
    generator: Any,
    cases: Sequence[BenchmarkCase],
    *,
    val_dataset: TokenBlockDataset | None = None,
    sampling_cfg: SamplingConfig | None = None,
    model_name: str = "custom-transformer",
    batch_size: int = 4,
    max_eval_batches: int | None = None,
) -> BenchmarkReport:
    """Evaluate a ``TextGenerator`` on perplexity and deterministic prompt cases."""
    ppl_report: PerplexityReport | None = None
    if val_dataset is not None:
        ppl_report = compute_perplexity(
            generator.model,
            val_dataset,
            batch_size=batch_size,
            max_batches=max_eval_batches,
            device=str(generator.device),
        )

    base_cfg = sampling_cfg if sampling_cfg is not None else SamplingConfig(temperature=0.0)
    results: list[BenchmarkCaseResult] = []
    tps_values: list[float] = []

    for case in cases:
        case_cfg = SamplingConfig(
            max_new_tokens=case.max_new_tokens,
            temperature=base_cfg.temperature,
            top_k=base_cfg.top_k,
            top_p=base_cfg.top_p,
            repetition_penalty=base_cfg.repetition_penalty,
            stop_on_eos=base_cfg.stop_on_eos,
            stop_sequences=base_cfg.stop_sequences,
            seed=base_cfg.seed,
        )
        gen = generator.generate(case.prompt, cfg=case_cfg)
        matched = tuple(sub for sub in case.expected_substrings if sub in gen.text)
        passed = len(matched) == len(case.expected_substrings)
        results.append(
            BenchmarkCaseResult(
                name=case.name,
                prompt=case.prompt,
                output=gen.text,
                passed=passed,
                matched_substrings=matched,
                latency_ms=gen.latency_ms,
                generated_tokens=gen.generated_tokens,
            )
        )
        if gen.tokens_per_second > 0.0:
            tps_values.append(gen.tokens_per_second)

    total = len(results)
    passed_count = sum(1 for item in results if item.passed)
    pass_rate = float(passed_count) / float(total) if total > 0 else 0.0
    avg_tps = sum(tps_values) / float(len(tps_values)) if tps_values else 0.0

    return BenchmarkReport(
        model_name=model_name,
        perplexity=ppl_report,
        pass_rate=pass_rate,
        passed_cases=passed_count,
        total_cases=total,
        avg_tokens_per_second=avg_tps,
        cases=tuple(results),
    )
