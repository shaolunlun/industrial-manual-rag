# Results

Built from the saved runs by `uv run python -m rag.compare table`. Don't edit by hand.

- *All evidence found* counts questions whose full evidence was in the chunks given to the LLM.
- *p* is the exact McNemar test on the questions that only one of the two gets right.
- Latency is from one laptop; Groq's is the request only, without waiting for the rate limit.
- Cost is what the tokens would cost on Groq's paid plan. Local models are priced as gpt-oss-20b. Actual spend: $0.

## Test questions: the final numbers

| Configuration | Correct | vs baseline (won/lost, p) | Faithful claims | Citations right | Unanswerable refused | Wrongly refused | All evidence found | MRR@10 | Latency p50 / p95 (s) | USD per 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 24/38 |  | 0.982 | 0.930 | 6/8 | 1/38 | 29/38 | 0.604 | 7.4 / 24.6 | 0.256 |
| dense-small-512-k5 | 22/38 | +4 / -6, p = 0.75 | 0.977 | 0.932 | 7/8 | 4/38 | 28/38 | 0.588 | 9.0 / 35.2 | 0.414 |

## Dev questions: used to choose the setup, so the best one looks a little too good

| Configuration | Correct | vs baseline (won/lost, p) | Faithful claims | Citations right | Unanswerable refused | Wrongly refused | All evidence found | MRR@10 | Latency p50 / p95 (s) | USD per 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 20/37 |  | 0.933 | 0.867 | 6/7 | 2/37 | 30/37 | 0.748 | 12.6 / 35.7 | 0.248 |
| baseline_repeat | 20/37 | +0 / -0, p = 1.00 | 0.933 | 0.867 | 6/7 | 2/37 | 30/37 | 0.748 | 6.4 / 17.4 | 0.248 |
| dense-small-512-k5 | 27/37 | +10 / -3, p = 0.09 | 0.946 | 0.871 | 6/7 | 2/37 | 34/37 | 0.773 | 10.1 / 28.9 | 0.408 |
| dense-small-512-k5-careful | 24/37 | +7 / -3, p = 0.34 | 0.965 | 0.867 | 5/7 | 2/37 | 34/37 | 0.773 | 10.5 / 30.2 | 0.432 |
| dense-small-512-k5-groq-120b | 27/37 | +10 / -3, p = 0.09 | 0.980 | 0.950 | 6/7 | 2/37 | 34/37 | 0.773 | 1.0 / 1.9 | 0.808 |
| dense-small-512-k5-groq-20b | 28/37 | +11 / -3, p = 0.06 | 0.973 | 0.877 | 6/7 | 3/37 | 34/37 | 0.773 | 0.8 / 1.1 | 0.410 |
| hybrid-small-512-k3 | 26/37 | +8 / -2, p = 0.11 | 0.847 | 0.765 | 5/7 | 0/37 | 33/37 | 0.788 | 9.6 / 20.2 | 0.274 |
| hybrid-small-512-k5 | 25/37 | +6 / -1, p = 0.12 | 0.849 | 0.817 | 5/7 | 1/37 | 35/37 | 0.788 | 9.3 / 25.7 | 0.412 |

## Procedure deviations

*Exactly right*: every flag right and none missing (cases with a documented procedure). *P / R*: precision / recall of the flags. Dev (20 cases, drafted) was used to build and tune the agent; test (24 cases: the 15 from Phase 3 and 9 written by the owner) was run once. Only the end-to-end agent has to find the procedure itself; dev has 3 cases with no documented procedure, test has none.

### Test cases: the final numbers

| Checker | Exactly right | vs one prompt (won/lost, p) | All flags P / R | Skipped P / R | Merged P / R | Reordered P / R | False alarms on clean cases | Procedure found | LLM calls | Latency p50 / p95 (s) | USD per 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one prompt (Phase 4 baseline) | 4/24 |  | 0.18 / 0.50 | 0.27 / 0.50 | 0.13 / 0.75 | 0.17 / 0.38 | 7 of 9 | given | 1.0 | 7.2 / 11.1 | 0.086 |
| one prompt, align first + rules | 5/24 | +2 / -1, p = 1 | 0.23 / 0.45 | 0.50 / 0.50 | 0.14 / 0.50 | 0.17 / 0.38 | 7 of 9 | given | 1.0 | 10.5 / 15.2 | 0.139 |
| agent, given the procedure | 20/24 | +16 / -0, p = 3.1e-05 | 0.70 / 0.80 | 0.86 / 0.75 | 0.33 / 0.75 | 1.00 / 0.88 | 1 of 9 | given | 1.0 | 9.6 / 19.4 | 0.113 |
| agent, given the procedure, + re-check | 18/24 | +15 / -1, p = 0.00052 | 0.64 / 0.80 | 0.88 / 0.88 | 0.22 / 0.50 | 0.88 / 0.88 | 1 of 9 | given | 2.1 | 17.8 / 30.8 | 0.189 |
| **agent, end to end (default)** | 19/24 | +15 / -0, p = 6.1e-05 | 0.58 / 0.70 | 0.62 / 0.62 | 0.22 / 0.50 | 1.00 / 0.88 | 1 of 9 | 23 of 24 | 2.0 | 17.6 / 35.0 | 0.218 |
| agent, end to end, + re-check | 17/24 | +14 / -1, p = 0.00098 | 0.52 / 0.70 | 0.60 / 0.75 | 0.11 / 0.25 | 0.88 / 0.88 | 1 of 9 | 23 of 24 | 3.1 | 23.3 / 42.6 | 0.297 |

### Dev cases

| Checker | Exactly right | vs one prompt (won/lost, p) | All flags P / R | Skipped P / R | Merged P / R | Reordered P / R | False alarms on clean cases | Procedure found | LLM calls | Latency p50 / p95 (s) | USD per 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one prompt (Phase 4 baseline) | 2/17 |  | 0.21 / 0.53 | 0.29 / 0.33 | 0.21 / 1.00 | 0.17 / 0.40 | 2 of 3 | given | 1.0 | 8.2 / 26.8 | 0.088 |
| one prompt, align first + rules | 4/17 | +2 / -0, p = 0.5 | 0.26 / 0.40 | 0.40 / 0.33 | 0.33 / 0.75 | 0.11 / 0.20 | 2 of 3 | given | 1.0 | 8.3 / 17.4 | 0.134 |
| agent, given the procedure | 13/17 | +12 / -1, p = 0.0034 | 0.69 / 0.73 | 0.62 / 0.83 | 0.50 / 0.50 | 1.00 / 0.80 | 0 of 3 | given | 1.0 | 11.1 / 19.9 | 0.111 |
| agent, given the procedure, + re-check | 12/17 | +11 / -1, p = 0.0063 | 0.62 / 0.67 | 0.67 / 0.67 | 0.20 / 0.25 | 1.00 / 1.00 | 0 of 3 | given | 2.2 | 16.8 / 30.1 | 0.188 |
| **agent, end to end (default)** | 14/17 | +13 / -1, p = 0.0018 | 0.75 / 0.80 | 0.62 / 0.83 | 0.67 / 0.50 | 1.00 / 1.00 | 0 of 3 | 17 of 17; said none 1 of 3 | 1.9 | 18.1 / 32.2 | 0.207 |
| agent, end to end, + re-check | 13/17 | +11 / -0, p = 0.00098 | 0.73 / 0.73 | 0.80 / 0.67 | 0.40 / 0.50 | 1.00 / 1.00 | 0 of 3 | 17 of 17; said none 1 of 3 | 3.2 | 23.8 / 43.2 | 0.292 |
