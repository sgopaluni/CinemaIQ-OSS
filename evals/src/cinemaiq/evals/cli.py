"""Typer CLI for the eval harness.

Usage:
    python -m cinemaiq.evals run \\
        --golden evals/golden/golden-v1.jsonl \\
        --out evals/reports/mini-eval-v1.md

    # with LLM judging (requires EC2 Spot vLLM up and INFERENCE_URL set):
    python -m cinemaiq.evals run --with-llm
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer

from cinemaiq.evals.runner import RunConfig, run_sync

app = typer.Typer(
    name="cinemaiq-evals",
    help="CinemaIQ evaluation harness.",
    no_args_is_help=True,
)


@app.callback()
def _root() -> None:
    """CinemaIQ evals CLI."""


GoldenOpt = Annotated[
    Path,
    typer.Option("--golden", help="Path to the golden JSONL.", exists=True, dir_okay=False),
]
OutOpt = Annotated[Path, typer.Option("--out", help="Markdown report output path.")]
RetrievalOpt = Annotated[str, typer.Option("--retrieval-url", help="Retrieval service base URL.")]
TopKOpt = Annotated[int, typer.Option("--top-k", min=1, max=50)]
CandidatesKOpt = Annotated[int, typer.Option("--candidates-k", min=1, max=200)]
WithLLMOpt = Annotated[
    bool, typer.Option("--with-llm/--no-llm", help="Score RAGAS metrics via LLM judge.")
]
InferenceOpt = Annotated[
    str | None,
    typer.Option(
        "--inference-url",
        help="vLLM/inference OpenAI-compat URL (or set INFERENCE_URL).",
    ),
]
InferenceKeyOpt = Annotated[
    str,
    typer.Option("--inference-api-key", help="Bearer token (or set VLLM_API_KEY)."),
]
InferenceModelOpt = Annotated[str, typer.Option("--inference-model")]


@app.command(help="Run the mini-eval and write a markdown report.")
def run(
    golden: GoldenOpt = Path("evals/golden/golden-v1.jsonl"),
    out: OutOpt = Path("evals/reports/mini-eval-latest.md"),
    retrieval_url: RetrievalOpt = "http://localhost:8001",
    top_k: TopKOpt = 5,
    candidates_k: CandidatesKOpt = 20,
    with_llm: WithLLMOpt = False,
    inference_url: InferenceOpt = None,
    inference_api_key: InferenceKeyOpt = "local-dev",
    inference_model: InferenceModelOpt = "google/gemma-4-2b-it",
) -> None:
    resolved_inference = inference_url or os.environ.get("INFERENCE_URL")
    if with_llm and not resolved_inference:
        raise typer.BadParameter(
            "--with-llm requires --inference-url or INFERENCE_URL in the environment "
            "(point at your EC2 Spot vLLM box's :8000/v1)."
        )
    cfg = RunConfig(
        golden_path=golden,
        retrieval_url=retrieval_url,
        output_path=out,
        top_k=top_k,
        candidates_k=candidates_k,
        with_llm=with_llm,
        inference_url=resolved_inference,
        inference_api_key=inference_api_key or os.environ.get("VLLM_API_KEY", "local-dev"),
        inference_model=inference_model,
    )
    path = run_sync(cfg)
    typer.echo(f"Wrote {path}")


if __name__ == "__main__":
    app()
