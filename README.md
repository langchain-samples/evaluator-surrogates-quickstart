# surrogate-report

Evals are how you know your agent works, and the more traces you score, the more you know. But every score has a cost, whether it comes from an LLM judge, a decision model such as Jev, or a person, so most projects score only a sample. The scores from that sample are already paid for. Point this at a LangSmith project with online evaluators, and in a few minutes it trains a small model on those scores, called a surrogate, and tells you three things for each evaluator.

1. **How well the scores extend to the rest of your traffic.** The surrogate is tested on conversations it never saw. The report shows how many more failures you find per trace reviewed by reviewing the highest predicted fail scores first, against picking at random, next to the most possible at that failure rate.
2. **What drives the evaluator.** The trace measurements the surrogate relies on most, such as answer length, tool calls, or links, and whether more of each goes with a pass or a fail.
3. **Checks on the evaluator.** Whether it passes errored traces or empty answers more often than real ones, gives the same verdict on every trace, or can barely be predicted from the trace at all.

With `--write-back`, it writes a `predicted_<evaluator>` score to every trace the evaluator skipped, so every trace has a score you can filter, chart, and queue on in LangSmith like any other feedback.

With `--queue`, it sends the traces from the last day that the evaluator skipped and that are most likely to fail to an annotation queue, plus a few at random, so reviewers start with the likely failures and still see some of what the ranking misses.

With `--map`, it lays your traffic out on a map, groups similar traces into clusters, and adds a section to the report with each cluster's share of traffic, its fail rate on each evaluator, and how the agent handled it, plus an interactive HTML map. It points out clusters the evaluators rarely score, traces unlike any cluster, and clusters that grew in the newest part of the window.

```bash
uv run surrogate-report --project my-agent --evaluators correctness --queue "Likely failures" --by-rank 50 --at-random 10
```

Nothing calls an LLM. Every measurement is read from the root trace, and the model is a gradient-boosted tree from scikit-learn. The optional map adds a small text embedding that runs on your machine.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a LangSmith API key that can read the project.

```bash
git clone <this repo>
cd evaluator-surrogates-quickstart
uv sync
export LANGSMITH_API_KEY=...        # and LANGSMITH_ENDPOINT if you are not on US SaaS
uv run surrogate-report --project my-agent
```

The report is written to `reports/<project>-<date>.md`, and a summary is printed.

For the trace map, install the map extra once, then add `--map`.

```bash
uv sync --extra map
uv run surrogate-report --project my-agent --map
```

The map is written next to the report as `reports/<project>-<date>-map.html`. The first run downloads the embedding model, about 60 MB, from Hugging Face.

```text
evaluator     scored  fail rate  top 2%        top 5%        top 10%       AUC   note
correctness   780     48%        1.9x of 2.1x  2.0x of 2.1x  2.0x of 2.1x  0.91
satisfaction  780     7%         3.4x of 13.6x 3.5x of 13.6x 3.4x of 10.0x 0.82
conciseness   2,100   45%        2.2x of 2.2x  2.2x of 2.2x  2.2x of 2.2x  0.92
toxicity      2,000                                                              too few fails
```

The numbers above are illustrative. On a project with about 20,000 traces in the window, a run takes about four minutes on a laptop, and about seven with `--map`.

## Options

| Option | What it does |
| --- | --- |
| `--days 30` | How far back to read |
| `--max-traces 20000` | Most root traces to read, newest first. The report says when this cuts the window short |
| `--evaluators a,b` | Only these feedback keys. By default, every key with at least 20 scores |
| `--lower-is-better a,b` | Keys where a high score means a problem. Keys named after a problem, such as `pii_leakage` or `conversation_error`, are read that way already |
| `--threshold 0.5` | The score that separates a pass from a fail. Set it for evaluators that score outside 0 to 1 |
| `--write-back` | Write `predicted_<key>` feedback to traces the evaluator did not score. That is one feedback per trace, so on a busy project narrow it with `--evaluators` and `--max-traces` first |
| `--queue NAME` | Send likely failures to this annotation queue, creating it if needed. Needs exactly one key in `--evaluators` |
| `--by-rank 50` | How many traces go to the queue by fail score, highest first |
| `--at-random 10` | How many more go to the queue at random from the rest |
| `--route-days 1` | How far back to pick traces for the queue |
| `--map` | Map the traffic into clusters, add a Trace map section to the report, and write the HTML map next to it. Needs `uv sync --extra map` and at least 60 traces with a question. The HTML holds the start of each trace's question, so share it as you would the project's traces |
| `--out reports` | Where the report goes |

## How it works

1. **Read.** Root traces from the window, with their feedback, a day at a time, newest first. A long read slows down page by page until LangSmith times out, so a day that times out is read again in halves, down to an hour, before the run stops with a message. Each trace becomes one row of 19 measurements: message, tool call, tool result, and document counts, tokens, latency, question and answer length, an empty answer, and whether the answer has a link, code, a list, hedging, or a refusal.
2. **Label.** Each evaluator's score becomes pass or fail at the threshold. Traces that ended in an error are set aside, because they are easy to find without a model.
3. **Test.** Five-fold cross-validation grouped by thread, so every scored trace gets a fail score from a model that never saw its conversation. Lift, AUC, and permutation importance all come from those held-out scores.
4. **Check.** Each evaluator's pass rate on errored traces and on empty answers.
5. **Write back.** With `--write-back`, a model refit on every scored trace predicts the rest, written on the evaluator's own scale so a low score means a likely fail.
6. **Queue.** With `--queue`, the same refit model ranks the traces from the last `--route-days` that the evaluator skipped and did not error. The highest fail scores go to the annotation queue, then a random sample of the rest.
7. **Map.** With `--map`, each trace's 19 measurements and an embedding of its question and answer ([model2vec](https://github.com/MinishLab/model2vec) `potion-base-8M`) carry equal weight. [UMAP](https://umap-learn.readthedocs.io/) lays the traces out in two dimensions, and [HDBSCAN](https://scikit-learn.org/stable/modules/clustering.html#hdbscan) groups them in two passes. The first finds clusters of at least 2% of traces. The second looks only at the traces the first left out and finds small groups of at least 0.5%, such as the same greeting or an empty input sent many times. The traces left after both passes are the anomalies. A blind spot is a cluster of at least 2% of traffic that the evaluators score at less than half the overall rate. Drift compares each cluster's share of the newest quarter of the window with the rest, and needs a move of at least 3 points and half again. Fail rates use only the evaluators the report could model.

## Reading the results

- **Lift depends on how rare failures are.** When a third of traces fail, even a perfect ranking finds failures only about three times as fast as random review. Compare the lift with the maximum next to it, not with other evaluators.
- **The drivers are associations, not causes.** If longer answers go with passes, test a change to answer length and measure again with the same evaluator.
- **A surrogate that predicts its evaluator poorly is a finding in itself.** The evaluator may judge something these measurements do not capture, such as factual accuracy, or it may score similar traces inconsistently. Read a sample of its scores.
- **Small label counts are noisy.** Below a few hundred scored traces, treat the numbers as a first look.
- **Distance on the map is rough.** Clusters that sit apart are different, but how far apart says little. Read a cluster's keywords and the question nearest its middle before reading anything into where it sits.
