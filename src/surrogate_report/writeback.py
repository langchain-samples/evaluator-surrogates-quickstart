"""Write predictions back to LangSmith as feedback, so they work in filters, dashboards,
and annotation queues like any other score."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langsmith import Client

from .traces import PREDICTED_PREFIX


def write_predictions(
    client: Client, project_id: str, key: str, run_ids: list[str], fail_scores: list[float], higher_is_better: bool
) -> int:
    """One ``predicted_<key>`` feedback per run, on the evaluator's own scale, so a low score
    means a likely fail when a high score means a pass."""

    def write(pair: tuple[str, float]) -> None:
        run_id, p_fail = pair
        client.create_feedback(
            run_id,
            key=f"{PREDICTED_PREFIX}{key}",
            score=float(1 - p_fail if higher_is_better else p_fail),
            feedback_source_type="model",
            session_id=project_id,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, zip(run_ids, fail_scores)))
    return len(run_ids)
