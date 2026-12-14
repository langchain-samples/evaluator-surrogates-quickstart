"""Send the traces most likely to fail to an annotation queue, plus a few at random, so
reviewers start with the likely failures and still see some of what the ranking misses."""

from __future__ import annotations

import random
from datetime import datetime, timezone

from langsmith import Client

from . import ls_runs


def started_after(start_time: str, since: datetime) -> bool:
    """Whether an ISO start time is at or after ``since``, treating a time without a zone as UTC."""
    try:
        start = datetime.fromisoformat(start_time)
    except ValueError:
        return False
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return start >= since


def pick(fail_scores: dict[str, float], by_rank: int, at_random: int, seed: int | None = None) -> tuple[list[str], list[str]]:
    """The run IDs with the highest fail scores, and a random sample of the rest."""
    ranked = sorted(fail_scores, key=fail_scores.get, reverse=True)
    rest = ranked[by_rank:]
    return ranked[:by_rank], random.Random(seed).sample(rest, min(at_random, len(rest)))


def send(client: Client, queue_name: str, project_id: str, run_ids: list[str], start_times: dict[str, str]) -> None:
    """Add the runs to the named annotation queue, creating the queue if it does not exist."""
    queue = next(client.list_annotation_queues(name=queue_name), None) or client.create_annotation_queue(name=queue_name)
    if run_ids:
        ls_runs.add_runs_to_queue(
            client,
            queue.id,
            runs=[{"run_id": r, "session_id": project_id, "start_time": start_times[r]} for r in run_ids],
        )
