"""Render the results as a Markdown report and a short terminal summary."""

from __future__ import annotations

from .features import FEATURES
from .model import BUDGETS, FOLDS

TOP_FEATURES = 5
MIN_IMPORTANCE = 0.0005  # below this a feature rounds to 0.0 AUC points
FEW_SCORED = 200


def _pct(x: float) -> str:
    return "under 1%" if 0 < x < 0.005 else f"{100 * x:.0f}%"  # a few traces should not read as none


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


MAX_MAP_EVALUATORS = 4
EXAMPLE_CHARS = 80


def _cell(text: str) -> str:
    """Text that is safe inside a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def map_section(m: dict | None, map_file: str) -> str:
    """The trace map: clusters, how much of each the evaluators scored and failed, and the
    blind spots, anomalies, and drift worth a look."""
    if m is None:
        return "## Trace map\n\nToo few traces with a question to draw a map.\n"
    named = [c for c in m["clusters"] if c["id"] != -1]
    n_small = sum(c.get("small", False) for c in named)
    outliers = next((c for c in m["clusters"] if c["id"] == -1), None)

    def name(c: dict) -> str:
        return "None" if c["id"] == -1 else f"{c['id']} (small)" if c.get("small") else str(c["id"])

    totals = {}
    for c in m["clusters"]:
        for k, (_, s) in c["fails"].items():
            totals[k] = totals.get(k, 0) + s
    keys = sorted(totals, key=lambda k: -totals[k])[:MAX_MAP_EVALUATORS]

    def fails(c: dict, k: str) -> str:
        f, s = c["fails"][k]
        return f"{_pct(f / s)} of {s:,}" if s else "none scored"

    left_off = f" ({m['n_no_question']:,} with no question left off)" if m["n_no_question"] else ""
    lines = [
        "## Trace map",
        "",
        f"{m['n']:,} traces are on the map{left_off}, in {len(named) - n_small} clusters"
        + (f" and {n_small} small groups" if n_small else "") + ". Similar traces sit close together, "
        "judged by the same measurements the surrogates use and a local embedding of the question and answer, so "
        f"similar questions land apart when the agent handled them differently. The interactive map is in `{map_file}`.",
        "",
        "Fails counts the scored traces in each cluster that did not error and that the evaluator failed. Recent "
        "share is the cluster's share of the newest quarter of the window."
        + (" Small groups hold under 2% of traces each, such as the same greeting or an empty input sent many times, "
           "and come from a second pass over the traces the clusters left out. None is traces unlike any of them."
           if n_small else ""),
        "",
        _table(["Cluster", "Traces", "Share", "Recent share", "Scored", *[f"{k} fails" for k in keys]],
               [[name(c), f"{c['n']:,}", _pct(c["share"]), _pct(c["share_recent"]),
                 f"{c['scored']:,}", *[fails(c, k) for k in keys]] for c in m["clusters"]]),
        "",
        _table(["Cluster", "Keywords", "How the agent handled it", "Question nearest the middle"],
               [[name(c), _cell(", ".join(c["keywords"])) or "none", c["behaviour"],
                 _cell(c["example"][:EXAMPLE_CHARS])] for c in named]),
        "",
        "**What to look at**",
        "",
    ]
    by_id = {c["id"]: c for c in m["clusters"]}
    blind = [f"cluster {i} is {_pct(by_id[i]['share'])} of traces and {_pct(by_id[i]['scored'] / by_id[i]['n'])} "
             f"of it was scored" for i in m["blind_spots"]]
    lines.append("- **Blind spots.** " + (_sentence("; ".join(blind)) + f", against {_pct(m['scored_share'])} "
                 "overall. Score more of these before trusting the pass rates there." if blind else
                 "No cluster of 2% of traffic or more is scored at less than half the overall rate."))
    if outliers:
        lines.append(f"- **Anomalies.** {outliers['n']:,} traces ({_pct(outliers['share'])}) are unlike any cluster"
                     + (" or small group" if n_small else "") + ". "
                     "The surrogate has seen few traces like them, so send them to human review whatever their "
                     "fail score.")
    moved = [f"cluster {i} went from {_pct(by_id[i]['share_early'])} to {_pct(by_id[i]['share_recent'])}"
             if i != -1 else f"traces unlike any cluster went from {_pct(by_id[i]['share_early'])} to "
             f"{_pct(by_id[i]['share_recent'])}" for i in m["drift"]]
    lines.append("- **Drift.** " + (_sentence("; ".join(moved)) + " of traces in the newest quarter of the window. "
                 "A shift like this moves an evaluator's average score without any change to the agent." if moved else
                 "No cluster's share moved by 3 points and half again between the newest quarter and the rest."))
    return "\n".join(lines) + "\n"


def render(project: str, meta: dict, results: list[dict], extra: str = "") -> str:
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
    return "\n".join(head + [_section(r, n_ok) for r in results] + ([extra] if extra else []) + tail) + "\n"


def terminal_summary(results: list[dict]) -> str:
    rows = _summary_rows(results)
    header = [h.lower() if h not in ("AUC",) else h for h in _HEADER]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return "\n".join(fmt.format(*row).rstrip() for row in [header, *rows])
