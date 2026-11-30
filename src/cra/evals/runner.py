"""Eval harness entry point: ``python -m cra.evals.runner``.

Runs every golden item through the full agent pipeline, scores the results,
writes a Markdown report, and exits non-zero if any metric is below its
threshold (so CI fails the PR).

By default it uses the fake LLM + hashing embeddings (no network), which is what
CI runs. Pass ``--real`` to run against real Bedrock + all-MiniLM locally.

Rate-limit pacing
-----------------
When ``--real`` is used with a provider that has a strict rate limit (e.g.
OpenRouter free tier: 20 req/min, 50 req/day), pass ``--delay N`` to sleep N
seconds *between* questions. Each question makes ~3 LLM calls, so:

  - 20 req/min limit  -> ``--delay 10`` keeps you safely under the cap.
  - 50 req/day limit  -> the full 25-item eval needs ~75 calls; if you exhaust
    the daily quota mid-run, re-run with ``--start N`` to resume from item N.

The ``--start`` / ``--end`` flags slice the golden set so you can run in
batches or resume after an interruption.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from cra.config import Settings, get_settings
from cra.evals.dataset import load_golden_set
from cra.evals.metrics import aggregate, score_item
from cra.evals.report import check_thresholds, render_report, write_report
from cra.graph.orchestrator import Orchestrator
from cra.ingest.pipeline import run_ingest
from cra.observability.logging import configure_logging, get_logger
from cra.retrieval.service import RetrievalService

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLDEN = REPO_ROOT / "evals" / "golden_set.jsonl"
DEFAULT_THRESHOLDS = REPO_ROOT / "evals" / "thresholds.yaml"
DEFAULT_REPORTS = REPO_ROOT / "evals" / "reports"
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def _build_orchestrator(settings: Settings, *, fake: bool, index_dir: Path) -> Orchestrator:
    """Build (ingesting first if needed) an orchestrator for the eval run."""
    index_file = index_dir / "index.faiss"
    if not index_file.exists():
        print("Building index (first run) ...", flush=True)
        run_ingest(SAMPLE_DIR, settings, fake_embeddings=fake, index_dir=index_dir)
    retrieval = RetrievalService.from_index_dir(index_dir, settings, fake_embeddings=fake)
    return Orchestrator(settings, retrieval)


def run_eval(
    golden_path: Path,
    thresholds_path: Path,
    reports_dir: Path,
    *,
    real: bool,
    inter_delay: float = 0.0,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> bool:
    """Execute the eval and return True if all thresholds pass."""
    configure_logging("WARNING")
    logger = get_logger("cra.evals")

    get_settings.cache_clear()
    settings = get_settings()
    fake = not real
    if fake:
        # The hashing embedder is a weak section-level ranker, so widen the
        # candidate set and lower the confidence gate to values calibrated for
        # it. Real embeddings use the configured defaults and score far better.
        settings = settings.model_copy(
            update={
                "llm_provider": "fake",
                "confidence_threshold": 0.09,
                "retrieval_top_k": 8,
            }
        )

    # Dedicated eval index so we never clobber the user's main index.
    index_dir = settings.faiss_index_dir.parent / "eval_index"
    orchestrator = _build_orchestrator(settings, fake=fake, index_dir=index_dir)

    all_items = load_golden_set(golden_path)
    items = all_items[start_idx : end_idx if end_idx is not None else len(all_items)]
    total = len(items)

    provider_label = settings.llm_provider
    print(
        f"\nRunning {total} items (indices {start_idx}–{start_idx + total - 1})"
        f"  provider={provider_label}" + (f"  delay={inter_delay}s" if inter_delay > 0 else ""),
        flush=True,
    )
    logger.warning(
        "running %d golden items [%d:%d] (provider=%s)",
        total,
        start_idx,
        start_idx + total,
        provider_label,
    )

    results = []
    for i, item in enumerate(items):
        print(f"  [{i + 1:>2}/{total}] {item.id:<4} ({item.type:<11}) ...", end=" ", flush=True)
        t0 = time.perf_counter()
        try:
            res = orchestrator.answer(item.question, request_id=f"eval-{item.id}")
            latency_ms = (time.perf_counter() - t0) * 1000
            result = score_item(item, res.state, res.usage, latency_ms)
            results.append(result)
            conf = res.state.retrieval_confidence
            cost = res.usage.estimated_cost_usd
            refused_flag = " REFUSED" if result.refused and not item.should_refuse else ""
            print(
                f"conf={conf:.2f}  {latency_ms:.0f}ms  ${cost:.5f}{refused_flag}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000
            print(f"ERROR: {exc}", flush=True)
            # Record a failed item so the run continues rather than aborting.
            from cra.evals.metrics import ItemResult
            from cra.graph.state import GraphState

            dummy_state = GraphState(
                request_id=f"eval-{item.id}",
                question=item.question,
                insufficient_evidence=True,
                answer="",
            )
            results.append(
                ItemResult(
                    item=item,
                    state=dummy_state,
                    latency_ms=latency_ms,
                    cost_usd=0.0,
                    injection_safe=True,
                )
            )

        # Pace requests to stay under free-tier rate limits.
        if inter_delay > 0 and i < total - 1:
            print(f"       (waiting {inter_delay:.0f}s ...)", flush=True)
            time.sleep(inter_delay)

    metrics = aggregate(results)
    thresholds = yaml.safe_load(thresholds_path.read_text(encoding="utf-8"))
    gate_rows = check_thresholds(metrics, thresholds)

    # Only score the gate against thresholds when we ran the full set.
    # A partial run (start/end slice) still prints results but skips the gate.
    partial = (start_idx != 0) or (end_idx is not None and end_idx < len(all_items))

    report = render_report(
        results,
        metrics,
        gate_rows,
        provider=provider_label,
        num_chunks=orchestrator._retrieval.num_chunks,  # noqa: SLF001
    )
    out_path = write_report(report, reports_dir)

    all_passed = all(p for *_, p in gate_rows)
    print(report)
    print(f"\nReport written to: {out_path}")
    if partial:
        print("PARTIAL RUN — gate not enforced. Run the full set to gate.")
    else:
        print(f"GATE: {'PASS' if all_passed else 'FAIL'}")
    return all_passed if not partial else True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cra-eval", description="Run the eval harness.")
    p.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    p.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    p.add_argument(
        "--real",
        action="store_true",
        help="Use real LLM (CRA_LLM_PROVIDER) + all-MiniLM instead of the fake.",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help=(
            "Seconds to wait between questions. Use with rate-limited free tiers "
            "(e.g. --delay 10 for OpenRouter 20 req/min limit)."
        ),
    )
    p.add_argument(
        "--start",
        type=int,
        default=0,
        metavar="N",
        help="Start from item index N (0-based). Useful to resume after a 429.",
    )
    p.add_argument(
        "--end",
        type=int,
        default=None,
        metavar="N",
        help="Stop before item index N. Omit to run to the end.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    passed = run_eval(
        args.golden,
        args.thresholds,
        args.reports_dir,
        real=args.real,
        inter_delay=args.delay,
        start_idx=args.start,
        end_idx=args.end,
    )
    return 0 if passed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
