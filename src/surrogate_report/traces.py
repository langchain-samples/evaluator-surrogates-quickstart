"""Read root traces and their evaluator scores from a LangSmith project."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from langsmith import Client

from .features import question_and_answer, trace_features

SELECTS = [
    "ID",
    "THREAD_ID",
    "START_TIME",
    "INPUTS",
    "OUTPUTS",
    "ERROR",
    "LATENCY_SECONDS",
    "PROMPT_TOKENS",
    "COMPLETION_TOKENS",
    "TOTAL_TOKENS",
    "FEEDBACK_STATS",
]
TEXT_CHARS = 1000  # question and answer text kept per trace, for the trace map
PREDICTED_PREFIX = "predicted_"  # keys this tool writes back, never trained on
_PROBLEM_WORDS = ("error", "leak", "pii", "toxic", "harm", "unsafe", "jailbreak")


@dataclass
class Trace:
    run_id: str
    group: str  # the conversation, or the trace itself, so a split keeps turns together
    start_time: str
    error: bool
    features: dict[str, float]
    scores: dict[str, float] = field(default_factory=dict)
    question: str = ""
    answer: str = ""


def fetch(client: Client, project_id: str, days: int, max_traces: int) -> list[Trace]:
    """Up to ``max_traces`` root traces from the last ``days`` days, newest first. Each run is
    reduced to its measurements and the start of its question and answer as it arrives, so
    the full trace text is never all held at once."""

    async def run() -> list[Trace]:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        traces = []
        async for r in client.runs.query(
            project_ids=[project_id], is_root=True, min_start_time=since, selects=SELECTS, page_size=500
        ):
            traces.append(to_trace(r))
            if len(traces) % 5000 == 0:
                print(f"    {len(traces):,} traces read", flush=True)
            if len(traces) >= max_traces:
                break
        return traces

    return asyncio.run(run())


def scores_of(run: Any) -> dict[str, float]:
    """Every numeric feedback key on the run as its mean score, except our own predictions."""
    out = {}
    for key, stats in (getattr(run, "feedback_stats", None) or {}).items():
        avg = stats.get("avg") if isinstance(stats, dict) else getattr(stats, "avg", None)
        if avg is not None and not key.startswith(PREDICTED_PREFIX):
            try:
                out[key] = float(avg)
            except (TypeError, ValueError):
                continue
    return out


def to_trace(run: Any) -> Trace:
    start = getattr(run, "start_time", None)
    question, answer, _ = question_and_answer(getattr(run, "inputs", None), getattr(run, "outputs", None))
    return Trace(
        run_id=str(run.id),
        group=str(getattr(run, "thread_id", None) or run.id),
        start_time=start.isoformat() if hasattr(start, "isoformat") else str(start or ""),
        error=bool(getattr(run, "error", None)),
        features=trace_features(run),
        scores=scores_of(run),
        question=question[:TEXT_CHARS],
        answer=answer[:TEXT_CHARS],
    )


def higher_is_better(key: str, lower_is_better: set[str] = frozenset()) -> bool:
    """Whether a high score means a pass. Keys named after a problem (error, leak, toxic, and
    so on) are read as 1 = problem unless negated (no_error, pii_free, non_toxic, harmless).
    Anything else is read as 1 = pass, the usual convention. Override with --lower-is-better."""
    if key in lower_is_better:
        return False
    words = [w for w in re.split(r"[^a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()) if w]
    for i, w in enumerate(words):
        if any(p in w for p in _PROBLEM_WORDS):
            negated = w.startswith(("no", "non")) or w.endswith(("free", "less"))
            negated = negated or (i > 0 and words[i - 1] in {"no", "non", "not", "without"})
            negated = negated or (i + 1 < len(words) and words[i + 1] in {"free", "less"})
            if not negated:
                return False
    return True
