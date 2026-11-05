"""Render the results as a Markdown report and a short terminal summary."""

from __future__ import annotations

from .features import FEATURES
from .model import BUDGETS, FOLDS

TOP_FEATURES = 5
MIN_IMPORTANCE = 0.0005  # below this a feature rounds to 0.0 AUC points
FEW_SCORED = 200


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _lift_cell(lifts: dict, b: float) -> str:
    return f"{lifts[b]['lift']:.1f}x of {lifts[b]['ceiling']:.1f}x"


def _summary_rows(results: list[dict]) -> list[list[str]]:
    rows = []
    for r in results:
        ev = r["eval"]
        if "skipped" in ev:
            rows.append([r["key"], f"{r['n_scored']:,}", "", "", "", "", "", ev["short"]])
        else:
            note = "few scored" if ev["n"] < FEW_SCORED else ""
            rows.append([r["key"], f"{ev['n']:,}", _pct(ev["fail_rate"]),
                         *(_lift_cell(ev["lifts"], b) for b in BUDGETS), f"{ev['auc']:.2f}", note])
    return rows


_HEADER = ["Evaluator", "Scored", "Fail rate", "Top 2%", "Top 5%", "Top 10%", "AUC", "Note"]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _drivers(ev: dict) -> str:
    order = sorted(range(len(FEATURES)), key=lambda i: -ev["importance"][i])[:TOP_FEATURES]
    rows = [[FEATURES[i], f"{100 * ev['importance'][i]:.1f}",
             {1.0: "a pass", -1.0: "a fail"}.get(float(ev["direction"][i]), "neither")]
            for i in order if ev["importance"][i] > MIN_IMPORTANCE]
    return _table(["Feature", "Importance", "More of it goes with"], rows) if rows else "No single feature stands out."


def _section(r: dict, n_ok: int) -> str:
    ev, key = r["eval"], r["key"]
    scale = "a pass" if r["higher_is_better"] else "a problem"
    lines = [f"## {key}", ""]
    if "skipped" in ev:
        lines += [f"A high score means {scale}. Not trained, because {ev['skipped']}.", ""]
    else:
        top = ev["lifts"][BUDGETS[-1]]
        lines += [
            f"A high score means {scale}. The evaluator scored {ev['n']:,} of the {n_ok:,} traces that did not "
            f"error ({_pct(ev['n'] / max(n_ok, 1))}), and {_pct(ev['fail_rate'])} of those failed."
            + (f" With fewer than {FEW_SCORED} scored traces, treat these numbers as a first look." if ev["n"] < FEW_SCORED else ""),
            "",
            f"**Review routing.** Of the {top['n_top']:,} traces with the highest fail scores (the top "
            f"{_pct(BUDGETS[-1])}), {_pct(top['fail_rate_top'])} had failed, against {_pct(ev['fail_rate'])} overall. "
            f"That is {top['lift']:.1f} times as many failures per trace reviewed as picking at random. "
            f"The most possible at this failure rate is {top['ceiling']:.1f} times.",
            "",
            "**What drives it.** How much worse the surrogate ranks failures when each feature is shuffled, "
            "on conversations it never saw, in AUC points.",
            "",
            _drivers(ev),
            "",
        ]
    if r["checks"]:
        c = r["checks"]
        (e_pass, e_n), (m_pass, m_n), (a_pass, a_n) = c["errored"], c["empty"], c["answered"]
        lines += [f"**Evaluator checks.** Passes {e_pass} of {e_n} traces that ended in an error and {m_pass} of "
                  f"{m_n} empty answers that did not error, against {a_pass:,} of {a_n:,} answers with content.", ""]
    lines += [f"- {f}" for f in r["flags"]] + ([""] if r["flags"] else [])
    if r.get("written") is not None:
        lines += [f"**Write-back.** Wrote `predicted_{key}` to {r['written']:,} traces the evaluator did not score.", ""]
    if r.get("routed"):
        q = r["routed"]
        days = f"{q['days']:g} day{'' if q['days'] == 1 else 's'}"
        lines += [f"**Review queue.** Of {q['candidates']:,} traces from the last {days} that the evaluator did not score, "
                  f"sent the {q['by_rank']:,} with the highest fail scores and {q['at_random']:,} more at random to the "
                  f"`{q['queue']}` annotation queue.", ""]
    return "\n".join(lines)


def render(project: str, meta: dict, results: list[dict]) -> str:
    n_ok = meta["n_traces"] - meta["n_errored"]
    window = (f"Read the newest {meta['n_traces']:,} root traces, from {meta['first']} to {meta['last']}, which is "
              f"less than the {meta['days']} days asked for. Raise --max-traces to cover more."
              if meta.get("truncated") else
              f"Read {meta['n_traces']:,} root traces from {meta['first']} to {meta['last']}.")
    head = [
        f"# Surrogate report for {project}",
        "",
        f"{window} They came from {meta['n_conversations']:,} conversations, and {meta['n_errored']:,} ended in an "
        "error. Errored traces are easy to find without a model, so each surrogate trains on the traces that did "
        f"not error and is tested on whole conversations it never saw ({FOLDS}-fold, grouped by thread).",
        "",
        "Lift is how many more failures per trace reviewed you find by reviewing the highest fail scores "
        "first, against picking at random, next to the most possible at that failure rate.",
        "",
        _table(_HEADER, _summary_rows(results)),
        "",
    ]
    tail = [
        "---",
        "",
        "These are associations in your traffic, not causes. To know whether a feature drives a score, change it "
        "and measure again with the same evaluators.",
        "",
        f"Generated {meta['generated']} by surrogate-report.",
    ]
    return "\n".join(head + [_section(r, n_ok) for r in results] + tail) + "\n"


def terminal_summary(results: list[dict]) -> str:
    rows = _summary_rows(results)
    header = [h.lower() if h not in ("AUC",) else h for h in _HEADER]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return "\n".join(fmt.format(*row).rstrip() for row in [header, *rows])
