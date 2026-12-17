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


WINDOW = timedelta(days=1)  # read the project a day at a time; long reads slow down page by page
MIN_WINDOW = timedelta(hours=1)  # a window that keeps timing out is split down to this size
RETRIES = 3  # tries for a window that times out at the smallest size
PAGE_SIZE = 500


class _Enough(Exception):
    """Stops the read once max_traces have been read."""


def _transient(e: Exception) -> bool:
    """A server timeout, a dropped connection, or a rate limit, which a retry can get past."""
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    return (isinstance(status, int) and (status >= 500 or status == 429)) or \
        type(e).__name__ in {"APITimeoutError", "APIConnectionError", "TimeoutError"}


def fetch(client: Client, project_id: str, days: int, max_traces: int, pause: float = 2.0) -> list[Trace]:
    """Up to ``max_traces`` root traces from the last ``days`` days, newest first.

    One query over a long window slows down page by page until the server times out, so the
    window is read a day at a time. A day that still times out is read again in halves, down
    to an hour, and an hour is tried a few times before giving up. Each run is reduced to its
    measurements and the start of its question and answer as it arrives, so the full trace
    text is never all held at once."""
    traces: list[Trace] = []
    seen: set[str] = set()  # a window read again after a timeout returns some runs twice

    async def window(lo: datetime, hi: datetime) -> None:
        async for r in client.runs.query(project_ids=[project_id], is_root=True, min_start_time=lo.isoformat(),
                                         max_start_time=hi.isoformat(), selects=SELECTS, page_size=PAGE_SIZE):
            if str(r.id) in seen:
                continue
            seen.add(str(r.id))
            traces.append(to_trace(r))
            if len(traces) % 5000 == 0:
                print(f"    {len(traces):,} traces read", flush=True)
            if len(traces) >= max_traces:
                raise _Enough

    async def read(lo: datetime, hi: datetime) -> None:
        for attempt in range(RETRIES):
            try:
                await window(lo, hi)
                return
            except _Enough:
                raise
            except Exception as e:
                if not _transient(e):
                    raise
                if hi - lo > MIN_WINDOW:
                    mid = lo + (hi - lo) / 2
                    await read(mid, hi)  # newer half first, to keep the newest-first order
                    await read(lo, mid)
                    return
                if attempt + 1 == RETRIES:
                    raise RuntimeError(
                        f"LangSmith kept timing out reading traces from {lo:%Y-%m-%d %H:%M} to {hi:%H:%M} UTC "
                        f"({type(e).__name__}). Try again in a few minutes, or lower --days or --max-traces.") from e
                await asyncio.sleep(pause * (attempt + 1))

    async def run() -> None:
        now = datetime.now(timezone.utc)
        since = now - timedelta(days=days)
        hi = now
        while hi > since:
            lo = max(since, hi - WINDOW)
            await read(lo, hi)
            hi = lo

    try:
        asyncio.run(run())
    except _Enough:
        pass
    return traces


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
