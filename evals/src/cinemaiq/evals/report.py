"""Markdown report writer for the mini-eval."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cinemaiq.evals.golden import GoldenItem
from cinemaiq.evals.retrieval_metrics import RetrievalScore

if TYPE_CHECKING:  # pragma: no cover
    from cinemaiq.evals.runner import RunConfig


@dataclass
class EvalRow:
    item: GoldenItem
    retrieved_movie_ids: list[str]
    contexts: list[str]
    retrieval: RetrievalScore
    answer: str | None
    rewritten_query: str | None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    faithfulness: float | None = None
    answer_relevance: float | None = None


def render_markdown_report(
    *,
    rows: list[EvalRow],
    summary: RetrievalScore,
    config: RunConfig,
    output_path: Path,
) -> Path:
    """Write a markdown report and return the path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines: list[str] = []
    lines.append(f"# CinemaIQ mini-eval — {ts}\n")
    lines.append("## Config\n")
    lines.append(f"- Golden: `{config.golden_path}`")
    lines.append(f"- Retrieval: `{config.retrieval_url}`")
    lines.append(f"- top_k: `{config.top_k}` &nbsp;|&nbsp; candidates_k: `{config.candidates_k}`")
    lines.append(
        f"- LLM judge: `{'enabled — ' + (config.inference_url or '') if config.with_llm else 'disabled'}`"
    )
    if config.with_llm:
        lines.append(f"- LLM model: `{config.inference_model}`")
    lines.append("")

    lines.append("## Summary\n")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| recall@{config.top_k} | **{summary.recall_at_k:.3f}** |")
    lines.append(f"| MRR | **{summary.mrr:.3f}** |")
    lines.append(f"| hit@{config.top_k} | **{summary.hit_at_k:.3f}** |")
    if config.with_llm:
        valid_faith = [r.faithfulness for r in rows if r.faithfulness is not None]
        valid_relv = [r.answer_relevance for r in rows if r.answer_relevance is not None]
        f_avg = sum(valid_faith) / len(valid_faith) if valid_faith else None
        r_avg = sum(valid_relv) / len(valid_relv) if valid_relv else None
        lines.append(f"| faithfulness | {_fmt(f_avg)} |")
        lines.append(f"| answer relevance | {_fmt(r_avg)} |")
    lines.append("")

    lines.append("## Per-question results\n")
    for r in rows:
        lines.append(f"### `{r.item.id}` — {r.item.category} / {r.item.difficulty}")
        lines.append(f"**Question:** {r.item.question}\n")
        lines.append(f"**Expected answer:** {r.item.expected_answer}\n")
        if r.item.expected_movie_ids:
            lines.append(f"**Expected movie ids:** `{', '.join(r.item.expected_movie_ids)}`")
        else:
            lines.append("**Expected movie ids:** _none (out-of-scope)_")
        if r.rewritten_query and r.rewritten_query != r.item.question:
            lines.append(f"**Rewritten query:** `{r.rewritten_query}`")
        lines.append(
            f"**Retrieved (in rank order):** `{', '.join(r.retrieved_movie_ids) or '(none)'}`\n"
        )
        lines.append(
            f"- recall@{config.top_k}: {r.retrieval.recall_at_k:.3f} &nbsp;|&nbsp; "
            f"MRR: {r.retrieval.mrr:.3f} &nbsp;|&nbsp; hit: {int(r.retrieval.hit_at_k)}"
        )
        if config.with_llm:
            lines.append(
                f"- faithfulness: {_fmt(r.faithfulness)} &nbsp;|&nbsp; "
                f"answer relevance: {_fmt(r.answer_relevance)}"
            )
            if r.answer:
                lines.append(f"\n> **Model answer:** {r.answer}\n")
        if "error" in r.diagnostics:
            lines.append(f"\n> ⚠ retrieval error: `{r.diagnostics['error']}`")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _fmt(x: float | None) -> str:
    return f"{x:.3f}" if x is not None else "_n/a_"
