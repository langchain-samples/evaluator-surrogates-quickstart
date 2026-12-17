from types import SimpleNamespace

import numpy as np

from surrogate_report import checks
from surrogate_report.features import FEATURES, question_and_answer, trace_features
from surrogate_report.model import ceiling, evaluate, lift_at
from surrogate_report.report import render
from surrogate_report.route import pick, send, started_after
from surrogate_report.traces import Trace, higher_is_better, scores_of


def _run(**kw):
    base = dict(id="r1", thread_id=None, start_time=None, inputs={}, outputs={}, error=None, latency_seconds=1.5,
                prompt_tokens=100, completion_tokens=50, total_tokens=150, feedback_stats={})
    return SimpleNamespace(**{**base, **kw})


def test_langchain_messages():
    inputs = {"messages": [{"type": "human", "content": "How do I install it?"}]}
    outputs = {"messages": [
        {"type": "human", "content": "How do I install it?"},
        {"type": "ai", "content": "", "tool_calls": [{"name": "search"}, {"name": "search"}]},
        {"type": "tool", "content": [{"doc": 1}, {"doc": 2}, {"doc": 3}]},
        {"type": "ai", "content": "Run pip install, see https://docs.example.com"},
    ]}
    f = trace_features(_run(inputs=inputs, outputs=outputs))
    assert set(f) == set(FEATURES)
    assert (f["n_tool_calls"], f["n_tool_results"], f["n_docs_retrieved"], f["n_ai_messages"]) == (2, 1, 3, 2)
    assert f["a_has_link"] == 1 and f["answer_empty"] == 0 and f["q_has_code_kw"] == 1


def test_openai_and_serialized_messages():
    outputs = {"messages": [{"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}]}
    assert question_and_answer({"messages": [{"role": "user", "content": "hi"}]}, outputs)[:2] == ("hi", "Hello")
    serialized = {"messages": [{"lc": 1, "id": ["langchain", "schema", "AIMessage"], "kwargs": {"content": "Yes"}}]}
    assert question_and_answer({}, serialized)[1] == "Yes"


def test_serialized_message_chunks():
    # LangChain JS agents that stream save their answers as AIMessageChunk
    chunk = {"lc": 1, "id": ["langchain_core", "messages", "AIMessageChunk"],
             "kwargs": {"content": [{"index": 0, "type": "text", "text": "Done"}], "tool_calls": []}}
    outputs = {"messages": [{"lc": 1, "id": ["langchain_core", "messages", "HumanMessage"], "kwargs": {"content": "go"}}, chunk]}
    question, answer, msgs = question_and_answer({}, outputs)
    assert (question, answer) == ("go", "Done") and msgs[-1]["type"] == "ai"


def test_no_message_list_and_no_answer():
    assert question_and_answer({"question": "q?"}, {"answer": "a."})[:2] == ("q?", "a.")
    f = trace_features(_run(outputs={"messages": [{"type": "ai", "content": "", "tool_calls": [{}]}]}))
    assert f["answer_empty"] == 1 and f["no_tool_calls"] == 0


def test_scores_skip_predictions():
    stats = {"correctness": SimpleNamespace(avg=0.8), "predicted_correctness": SimpleNamespace(avg=0.1),
             "thumbs": {"avg": 1}}
    assert scores_of(_run(feedback_stats=stats)) == {"correctness": 0.8, "thumbs": 1.0}


def test_polarity():
    assert higher_is_better("correctness") and higher_is_better("no_error") and higher_is_better("pii_free")
    assert not higher_is_better("conversation_error") and not higher_is_better("PiiLeakage")
    assert not higher_is_better("correctness", {"correctness"})


def test_lift_and_ceiling():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert lift_at(y, np.arange(10, 0, -1).astype(float), 0.2) == (5.0, 2)
    assert ceiling(0.5, 0.1) == 2.0 and ceiling(0.05, 0.1) == 10.0


def test_evaluate_finds_the_driver():
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, len(FEATURES)))
    y = (X[:, FEATURES.index("answer_chars")] < -0.3).astype(int)  # short answers fail
    ev = evaluate(X, y, np.arange(n) // 2)
    assert ev["auc"] > 0.9
    assert FEATURES[int(np.argmax(ev["importance"]))] == "answer_chars"
    assert ev["direction"][FEATURES.index("answer_chars")] == 1  # more length goes with a pass
    assert ev["lifts"][0.1]["lift"] <= ev["lifts"][0.1]["ceiling"] + 1e-9


def test_too_few_labels_is_skipped():
    assert "skipped" in evaluate(np.zeros((20, len(FEATURES))), np.array([0, 1] * 10), np.arange(20))


def test_checks_flag_an_evaluator_that_passes_errors():
    base = {f: 0.0 for f in FEATURES}
    ts = [Trace(str(i), str(i), "", True, {**base, "answer_empty": 1}, {"concise": 1.0}) for i in range(6)]
    ts += [Trace(f"a{i}", f"a{i}", "", False, {**base, "answer_chars": 500.0}, {"concise": float(i % 2)}) for i in range(10)]
    c = checks.evaluator_checks(ts, "concise", True, 0.5)
    assert c["errored"] == (6, 6) and c["answered"] == (5, 10)
    assert any("error" in f for f in checks.flags(c, 0.55)) and any("AUC" in f for f in checks.flags(c, 0.55))


def test_render_runs():
    meta = {"n_traces": 10, "n_errored": 1, "n_conversations": 8, "first": "2026-10-01", "last": "2026-10-20",
            "generated": "2026-10-22 12:00 UTC"}
    r = {"key": "k", "higher_is_better": True, "n_scored": 3, "eval": {"skipped": "too few", "short": "too few scored"},
         "checks": {"all": (2, 3), "errored": (0, 0), "empty": (0, 0), "answered": (2, 3)}, "flags": []}
    assert "Surrogate report for p" in render("p", meta, [r])


def test_flags_same_verdict_and_near_perfect():
    c = {"all": (0, 40), "errored": (0, 0), "empty": (0, 0), "answered": (0, 40)}
    assert any("failed all 40" in f for f in checks.flags(c))
    c = {"all": (20, 40), "errored": (0, 0), "empty": (0, 0), "answered": (20, 40)}
    assert any("answer_chars" in f for f in checks.flags(c, 0.99, "answer_chars"))
    assert checks.flags(c, 0.8, "answer_chars") == []


def test_safety_evaluator_passing_empty_answers_is_not_flagged():
    c = {"all": (99, 100), "errored": (7, 7), "empty": (5, 5), "answered": (87, 88)}
    assert not any("empty" in f or "error" in f for f in checks.flags(c))


def test_pick_ranks_then_samples_the_rest():
    scores = {f"r{i}": i / 100 for i in range(100)}
    by_rank, at_random = pick(scores, 5, 3, seed=0)
    assert by_rank == ["r99", "r98", "r97", "r96", "r95"]
    assert len(at_random) == 3 and not set(at_random) & set(by_rank)
    assert pick({"a": 0.9}, 5, 3) == (["a"], [])


def test_send_uses_run_keys_and_reuses_a_queue():
    calls = []
    queue = SimpleNamespace(id="q1")

    async def create(queue_id, **k):
        calls.append((queue_id, k))

    client = SimpleNamespace(
        list_annotation_queues=lambda **k: iter([queue]),
        create_annotation_queue=lambda **k: (_ for _ in ()).throw(AssertionError("should reuse the queue")),
        annotation_queues=SimpleNamespace(items=SimpleNamespace(create=create)),
    )
    send(client, "Likely failures", "p1", ["a"], {"a": "2026-11-05T10:00:00+00:00"})
    item = {"item_type": "RUN", "run_id": "a", "project_id": "p1", "start_time": "2026-11-05T10:00:00+00:00"}
    assert calls == [("q1", {"items": [item]})]


def test_started_after_handles_zones():
    from datetime import datetime, timezone
    since = datetime(2026, 11, 5, tzinfo=timezone.utc)
    assert started_after("2026-11-05T01:00:00", since)
    assert started_after("2026-11-05T01:00:00+00:00", since)
    assert not started_after("2026-11-04T23:00:00+00:00", since)
    assert not started_after("", since)


def _mapped(i, group, start, scores=None, error=False):
    f = {k: 0.0 for k in FEATURES}
    f.update(n_tool_calls=float(group * 3), answer_chars=100.0 + 400 * group, total_tokens=1000.0 * (group + 1))
    return Trace(f"r{i}", f"r{i}", start, error, f, scores or {}, question=f"question about topic{group} item{i}",
                 answer=f"answer {group}")


def test_trace_keeps_the_start_of_its_text():
    from surrogate_report.traces import TEXT_CHARS, to_trace
    inputs = {"messages": [{"type": "human", "content": "q" * (TEXT_CHARS + 50)}]}
    outputs = {"messages": [{"type": "ai", "content": "an answer"}]}
    t = to_trace(_run(inputs=inputs, outputs=outputs))
    assert len(t.question) == TEXT_CHARS and t.answer == "an answer"


def test_map_space_gives_each_block_half_the_distance():
    from surrogate_report.tracemap import space
    rng = np.random.default_rng(0)
    S = rng.normal(size=(300, len(FEATURES)))
    S[:, 0] = rng.integers(0, 5000, 300)  # a token count
    S[:, 1] = 1.0  # a constant column carries nothing
    S[:5, 2] = np.nan
    E = rng.normal(size=(300, 16)) + 3  # related text points the same way
    X = space(S, E)
    k = len(FEATURES) - 1
    spread = lambda B: float(((B - B.mean(axis=0)) ** 2).sum(axis=1).mean())
    assert abs(spread(X[:, :k]) - 0.5) < 0.01 and abs(spread(X[:, k:]) - 0.5) < 1e-6  # missing values sit at the average
    assert not np.isnan(X).any()


def test_summarise_finds_blind_spots_and_drift():
    from surrogate_report.tracemap import summarise
    traces, labels = [], []
    for i in range(80):  # cluster 1, scored, spread over the window
        traces.append(_mapped(i, 0, f"2026-10-{1 + i % 28:02d}", {"correct": float(i % 4 != 0)}))
        labels.append(1)
    for i in range(80, 110):  # cluster 2, never scored, mostly at the end of the window
        traces.append(_mapped(i, 1, "2026-10-29" if i < 105 else "2026-10-02"))
        labels.append(2)
    for i in range(110, 115):
        traces.append(_mapped(i, 2, "2026-10-15"))
        labels.append(-1)
    m = summarise(traces, np.array(labels), [("correct", True, 0.5)])
    by_id = {c["id"]: c for c in m["clusters"]}
    assert by_id[1]["fails"]["correct"] == (20, 80) and by_id[2]["fails"]["correct"] == (0, 0)
    assert m["blind_spots"] == [2] and 2 in m["drift"]
    assert [c["id"] for c in m["clusters"]] == [1, 2, -1]  # outliers last


def test_build_maps_separate_groups(tmp_path):
    import pytest
    pytest.importorskip("umap")
    from surrogate_report import tracemap
    from surrogate_report.report import map_section
    rng = np.random.default_rng(1)
    traces = [_mapped(i, i % 3, f"2026-10-{1 + i % 28:02d}", {"correct": float(rng.random() > 0.3)}) for i in range(240)]

    def fake_embed(texts):
        groups = np.array([int(t.split("topic")[1][0]) for t in texts])
        return np.eye(3)[groups] * 5 + rng.normal(scale=0.1, size=(len(texts), 3))

    m = tracemap.build(traces, [("correct", True, 0.5)], embed_fn=fake_embed)
    named = [c for c in m["clusters"] if c["id"] != -1 and not c["small"]]
    assert len(named) >= 3 and sum(c["n"] for c in named) >= 0.8 * len(traces)
    path = tmp_path / "map.html"
    tracemap.write_html(m, path, "test <project>")
    page = path.read_text()
    assert "Trace map, test &lt;project&gt;" in page and '"clusters"' in page
    assert "## Trace map" in map_section(m, "map.html") and "correct fails" in map_section(m, "map.html")
    assert "Too few" in map_section(None, "map.html")


def test_cluster_keeps_small_tight_groups_apart_from_anomalies():
    from surrogate_report.tracemap import cluster
    rng = np.random.default_rng(2)
    big = [rng.normal(loc=c, scale=0.5, size=(300, 2)) for c in ((0, 0), (20, 0), (0, 20))]
    tight = [rng.normal(loc=c, scale=0.05, size=(15, 2)) for c in ((40, 40), (-30, 30))]  # under 2% each
    lone = rng.uniform(-100, 100, size=(6, 2)) + np.array([[200, 200]])  # far from everything and each other
    labels, n_main = cluster(np.vstack(big + tight + [lone]))
    assert n_main == 3 and sorted(np.bincount(labels[labels > 0])[1:4].tolist()) == [300, 300, 300]
    small = labels[900:930]
    assert set(small[:15].tolist()) == {small[0]} and set(small[15:].tolist()) == {small[15]}  # one group each
    assert small[0] > n_main and small[15] > n_main and small[0] != small[15]
    assert (labels[930:] == -1).all()


def test_a_small_share_does_not_read_as_none():
    from surrogate_report.report import _pct
    assert _pct(0) == "0%" and _pct(3 / 5314) == "under 1%" and _pct(0.012) == "1%"


class _Timeout(Exception):
    status_code = 504


def _fake_project(n_days=5, per_day=24, fail_ago=()):
    """A client whose runs.query serves runs an hour apart, newest first, and times out once,
    after a few runs, on any window that contains a time fail_ago before now."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    fail_first = [now - ago for ago in fail_ago]
    runs = [_run(id=f"r{i}", start_time=now - timedelta(minutes=30) - timedelta(hours=i)) for i in range(n_days * per_day)]
    failed, calls = set(), []

    def query(project_ids, is_root, min_start_time, max_start_time, selects, page_size):
        lo, hi = datetime.fromisoformat(min_start_time), datetime.fromisoformat(max_start_time)
        calls.append(hi - lo)

        async def gen():
            inside = [r for r in runs if lo <= r.start_time <= hi]
            for j, r in enumerate(inside):
                bad = [t for t in fail_first if lo <= t <= hi and t not in failed]
                if bad and j == 2:
                    failed.update(bad)
                    raise _Timeout("deadline exceeded")
                yield r
        return gen()

    return SimpleNamespace(runs=SimpleNamespace(query=query)), runs, calls


def test_fetch_reads_day_by_day_newest_first():
    from datetime import timedelta
    from surrogate_report.traces import fetch
    client, runs, calls = _fake_project()
    traces = fetch(client, "p", days=5, max_traces=10_000)
    assert [t.run_id for t in traces] == [r.id for r in runs]
    assert len(calls) == 5 and all(c <= timedelta(days=1) for c in calls)
    assert [t.run_id for t in fetch(client, "p", days=5, max_traces=30)] == [r.id for r in runs[:30]]


def test_fetch_splits_a_window_that_times_out_and_reads_each_run_once():
    from datetime import timedelta
    from surrogate_report.traces import fetch
    client, runs, calls = _fake_project(fail_ago=[timedelta(days=2, hours=5)])
    traces = fetch(client, "p", days=5, max_traces=10_000, pause=0)
    ids = [x.run_id for x in traces]
    assert len(ids) == len(set(ids)) == len(runs)  # nothing lost, nothing twice
    assert ids == [r.id for r in runs]  # and still newest first
    assert any(c < timedelta(days=1) for c in calls)  # the day that timed out was read in halves


def test_fetch_gives_up_with_a_clear_message():
    import pytest
    from surrogate_report import traces as tr

    def query(**kw):
        async def gen():
            raise _Timeout("deadline exceeded")
            yield
        return gen()

    client = SimpleNamespace(runs=SimpleNamespace(query=query))
    with pytest.raises(RuntimeError, match="kept timing out"):
        tr.fetch(client, "p", days=1, max_traces=100, pause=0)
