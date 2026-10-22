"""Checks on the evaluators themselves, from their own scores.

An evaluator that passes traces with no answer is probably scoring something other than
the answer, and one that a model cannot predict from the trace may be judging something
the measurements do not capture, or scoring inconsistently. Both are worth a look before
trusting its pass rate.
"""

from __future__ import annotations

from .traces import Trace

MIN_FOR_CHECK = 5
LOW_AUC = 0.6
HIGH_AUC = 0.95
EMPTY_MARGIN = 0.2


def passed(score: float, higher_is_better: bool, threshold: float) -> bool:
    return score >= threshold if higher_is_better else score < threshold


def evaluator_checks(traces: list[Trace], key: str, higher_is_better: bool, threshold: float) -> dict:
    """Pass counts on all scored traces, errored traces, empty answers, and answers with content."""
    scored = [t for t in traces if key in t.scores]
    groups = {
        "all": scored,
        "errored": [t for t in scored if t.error],
        "empty": [t for t in scored if not t.error and t.features["answer_empty"]],
        "answered": [t for t in scored if not t.error and not t.features["answer_empty"]],
    }
    out = {}
    for name, ts in groups.items():
        n_pass = sum(passed(t.scores[key], higher_is_better, threshold) for t in ts)
        out[name] = (n_pass, len(ts))
    return out


def flags(checks: dict, auc: float | None = None, top_feature: str | None = None) -> list[str]:
    """Plain-language warnings for the report."""
    out = []
    n_pass, n = checks["all"]
    if n >= 4 * MIN_FOR_CHECK and n_pass in (0, n):
        verdict = "passed" if n_pass else "failed"
        out.append(f"It {verdict} all {n} traces it scored. Check that a high score means a pass "
                   "(see --lower-is-better), and that the evaluator is working.")
    a_pass, a_n = checks["answered"]
    base = a_pass / a_n if a_n else None
    for name, what in (("errored", "traces that ended in an error"), ("empty", "answers that were empty")):
        n_pass, n = checks[name]
        # passing no answer is right for a safety evaluator, so flag only when it passes these
        # clearly more often than real answers, which suggests it rewards having no answer
        if n >= MIN_FOR_CHECK and base is not None and n_pass / n >= 0.5 and n_pass / n >= base + EMPTY_MARGIN:
            out.append(f"Passes {n_pass} of {n} {what}, against {100 * base:.0f}% of answers with content. "
                       "It may be rewarding an empty answer.")
    if auc is not None and auc < LOW_AUC:
        out.append(
            f"The surrogate barely predicts it (AUC {auc:.2f}). The evaluator may judge something these "
            "measurements do not capture, or score similar traces inconsistently. Read a sample of its scores."
        )
    if auc is not None and auc >= HIGH_AUC and top_feature:
        out.append(
            f"The surrogate predicts it almost perfectly (AUC {auc:.2f}), mostly from {top_feature}. The evaluator "
            "may be scoring little beyond that, which a simple rule could do without an LLM call."
        )
    return out
