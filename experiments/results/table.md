# Results

Built from the saved runs by `uv run python -m rag.compare table`. Don't edit by hand.

- *All evidence found* counts questions whose full evidence was in the chunks given to the LLM.
- *p* is the exact McNemar test on the questions that only one of the two gets right.
- Latency is from one laptop; Groq's is the request only, without waiting for the rate limit.
- Cost is what the tokens would cost on Groq's paid plan. Local models are priced as gpt-oss-20b. Actual spend: $0.

## Dev questions: used to choose the setup, so the best one looks a little too good

| Configuration | Correct | vs baseline (won/lost, p) | Faithful claims | Citations right | Unanswerable refused | Wrongly refused | All evidence found | MRR@10 | Latency p50 / p95 (s) | USD per 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 20/37 |  | 0.933 | 0.867 | 6/7 | 2/37 | 30/37 | 0.748 | 12.6 / 35.7 | 0.248 |
| baseline_repeat | 20/37 | +0 / -0, p = 1.00 | 0.933 | 0.867 | 6/7 | 2/37 | 30/37 | 0.748 | 6.4 / 17.4 | 0.248 |
| dense-small-512-k5 | 27/37 | +10 / -3, p = 0.09 | 0.946 | 0.871 | 6/7 | 2/37 | 34/37 | 0.773 | 10.1 / 28.9 | 0.408 |
| dense-small-512-k5-careful | 24/37 | +7 / -3, p = 0.34 | 0.965 | 0.867 | 5/7 | 2/37 | 34/37 | 0.773 | 10.5 / 30.2 | 0.432 |
| hybrid-small-512-k3 | 26/37 | +8 / -2, p = 0.11 | 0.847 | 0.765 | 5/7 | 0/37 | 33/37 | 0.788 | 9.6 / 20.2 | 0.274 |
| hybrid-small-512-k5 | 25/37 | +6 / -1, p = 0.12 | 0.849 | 0.817 | 5/7 | 1/37 | 35/37 | 0.788 | 9.3 / 25.7 | 0.412 |
