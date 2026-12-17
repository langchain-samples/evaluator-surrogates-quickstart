"""Train a small model on each evaluator's scores in a LangSmith project, test it on
conversations it never saw, and report how well it routes review, what drives each
evaluator, and where the evaluators themselves may be scoring the wrong thing."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from langsmith import Client

from . import checks as chk
from . import tracemap
from .features import FEATURES
from .model import MIN_EACH, evaluate, fit_and_score
from .report import map_section, render, terminal_summary
from .route import pick, send, started_after
from .traces import Trace, fetch, higher_is_better
from .writeback import write_predictions

DEFAULT_THRESHOLD = 0.5


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="surrogate-report", description=__doc__)
    p.add_argument("--project", required=True, help="LangSmith tracing project name")
    p.add_argument("--days", type=int, default=30, help="how far back to read (default 30)")
    p.add_argument("--max-traces", type=int, default=20000, help="most root traces to read (default 20000)")
    p.add_argument("--evaluators", default="", help="comma-separated feedback keys (default: every key with enough scores)")
    p.add_argument("--lower-is-better", default="", help="comma-separated keys where a high score means a problem")
    p.add_argument("--threshold", type=float, default=None, help="score that separates pass from fail (default 0.5)")
    p.add_argument("--write-back", action="store_true",
                   help="write predicted_<key> feedback to every trace the evaluator did not score")
    p.add_argument("--queue", default="",
                   help="send the evaluator's likeliest failures from the last --route-days to this annotation queue")
    p.add_argument("--by-rank", type=int, default=50, help="traces sent to the queue by fail score (default 50)")
    p.add_argument("--at-random", type=int, default=10, help="traces sent to the queue at random (default 10)")
    p.add_argument("--route-days", type=float, default=1, help="how far back to pick traces for the queue (default 1)")
    p.add_argument("--map", action="store_true",
                   help="map the traffic into clusters and write an HTML map next to the report (needs the map extra)")
    p.add_argument("--out", default="reports", help="folder for the Markdown report (default reports/)")
    return p.parse_args(argv)


def _matrix(traces: list[Trace]) -> np.ndarray:
    return np.array([[t.features[f] for f in FEATURES] for t in traces], dtype=float).reshape(-1, len(FEATURES))


def _one(key: str, traces: list[Trace], args: argparse.Namespace, lower: set[str], client: Client,
         project_id: str) -> dict:
    hib = higher_is_better(key, lower)
    threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
    ok = [t for t in traces if not t.error]
    labeled = [t for t in ok if key in t.scores]
    X = _matrix(labeled)
    y = np.array([int(not chk.passed(t.scores[key], hib, threshold)) for t in labeled])
    if args.threshold is None and any(not 0 <= t.scores[key] <= 1 for t in traces if key in t.scores):
        ev = {"skipped": "its scores run outside 0 to 1, so set --threshold to the score that separates pass "
                         "from fail", "short": "set --threshold"}
        return {"key": key, "higher_is_better": hib, "n_scored": len(labeled), "eval": ev, "checks": None,
                "flags": []}
    ev = evaluate(X, y, np.array([t.group for t in labeled]))
    top = FEATURES[int(np.argmax(ev["importance"]))] if "importance" in ev else None
    checks = chk.evaluator_checks(traces, key, hib, threshold)
    result = {"key": key, "higher_is_better": hib, "n_scored": len(labeled), "eval": ev, "checks": checks,
              "flags": chk.flags(checks, ev.get("auc"), top)}
    if (args.write_back or args.queue) and "skipped" not in ev:
        new = [t for t in ok if key not in t.scores]
        fail_scores = fit_and_score(X, y, _matrix(new)) if new else []
        if args.write_back:
            result["written"] = write_predictions(client, project_id, key, [t.run_id for t in new], list(fail_scores), hib)
        if args.queue:
            since = datetime.now(timezone.utc) - timedelta(days=args.route_days)
            recent = {t.run_id: float(s) for t, s in zip(new, fail_scores) if started_after(t.start_time, since)}
            by_rank, at_random = pick(recent, args.by_rank, args.at_random)
            send(client, args.queue, project_id, by_rank + at_random, {t.run_id: t.start_time for t in new})
            result["routed"] = {"queue": args.queue, "by_rank": len(by_rank), "at_random": len(at_random),
                                "days": args.route_days, "candidates": len(recent)}
    return result


def main(argv: list[str] | None = None) -> int:
    args = _args(argv)
    if args.map and (need := tracemap.missing()):
        print(need)
        return 1
    client = Client()
    project = client.read_project(project_name=args.project)
    print(f"Reading up to {args.max_traces:,} root traces from the last {args.days} days of {args.project}", flush=True)
    traces = fetch(client, str(project.id), args.days, args.max_traces)
    if not traces:
        print("No root traces in that window.")
        return 1
    counts = Counter(k for t in traces for k in t.scores)
    keys = [k.strip() for k in args.evaluators.split(",") if k.strip()]
    keys = keys or [k for k, n in counts.most_common() if n >= 2 * MIN_EACH]
    if not keys:
        print("No evaluator has enough scores in that window. Seen:", dict(counts) or "none")
        return 1
    if args.queue and len(keys) != 1:
        print("--queue sends one evaluator's likely failures, so name that evaluator with --evaluators.")
        return 1
    lower = {k.strip() for k in args.lower_is_better.split(",") if k.strip()}
    if args.write_back:
        print("Writing predictions back to the project as feedback", flush=True)
    results = []
    for key in keys:
        print(f"  {key}", flush=True)
        results.append(_one(key, traces, args, lower, client, str(project.id)))
    starts = sorted(t.start_time[:10] for t in traces if t.start_time)
    meta = {
        "n_traces": len(traces),
        "n_errored": sum(t.error for t in traces),
        "n_conversations": len({t.group for t in traces}),
        "first": starts[0] if starts else "?",
        "last": starts[-1] if starts else "?",
        "days": args.days,
        "truncated": len(traces) >= args.max_traces,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', args.project)}-{meta['generated'][:10]}.md"
    extra, trace_map, map_path = "", None, path.with_name(path.stem + "-map.html")
    if args.map:
        print("Mapping the traffic", flush=True)
        threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
        # only the evaluators the report could model, so the map's fail columns match its table
        evaluators = [(r["key"], r["higher_is_better"], threshold) for r in results
                      if "skipped" not in r["eval"]]
        trace_map = tracemap.build(traces, evaluators)
        if trace_map:
            tracemap.write_html(trace_map, map_path, args.project)
        extra = map_section(trace_map, map_path.name)
    path.write_text(render(args.project, meta, results, extra))
    print()
    print(terminal_summary(results))
    for r in results:
        if r.get("routed"):
            q = r["routed"]
            print(f"\nSent {q['by_rank']} traces by fail score and {q['at_random']} at random to the '{q['queue']}' queue")
    if trace_map:
        n_out = next((c["n"] for c in trace_map["clusters"] if c["id"] == -1), 0)
        n_small = sum(c["small"] for c in trace_map["clusters"])
        n_clusters = sum(c["id"] != -1 for c in trace_map["clusters"]) - n_small
        print(f"\nMapped {trace_map['n']:,} traces into {n_clusters} clusters and {n_small} small groups, with "
              f"{n_out:,} unlike any of them. "
              f"Map written to {map_path}")
    elif args.map:
        print("\nToo few traces with a question to draw a map.")
    print(f"\nReport written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
