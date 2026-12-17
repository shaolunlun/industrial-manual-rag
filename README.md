# Industrial Manual RAG Assistant (work in progress)

A retrieval-augmented assistant for public industrial safety procedures and equipment manuals. It:

1. answers technician questions with **document + page citations**, and refuses when the manuals don't contain the answer;
2. includes an agent tool that compares a described sequence of steps with the documented procedure and flags **reordered, merged and skipped** steps;
3. ships with an **evaluation suite** covering retrieval, generation, refusals, the deviation checker, latency and cost.

The project is being built in phases. Architecture and instructions on how to run it will be added once all parts exist.

## Baseline results (development questions)

Setup: 256-token chunks, bge-small embeddings, exact dense search, top 5, qwen3:8b running locally. 44 questions: 37 that the manuals can answer and 7 that they can't. Another 46 questions are held back for the final numbers and haven't been run yet.

| | Value | 95% interval | Scored by |
|---|---|---|---|
| A passage with the evidence is in the top 5 (hit@5) | 86.5% | 72–94% | code |
| All the evidence needed is in the top 5 (all@5) | 81.1% | 66–91% | code |
| MRR@10 | 0.748 | | code |
| Fully correct answers (every key fact, no contradiction) | 54.1% | 38–69% | LLM judge |
| Key facts present, average per answer | 79.1% | | LLM judge |
| Claims supported by the retrieved text (faithfulness) | 93.3% of 90 | 86–97% | LLM judge |
| Claims supported by the source they cite | 86.7% of 90 | 78–92% | LLM judge |
| Unanswerable questions refused | 6 of 7 | 49–97% | code |
| Answerable questions wrongly refused | 2 of 37 | 1–18% | code |
| Latency, median / 95th percentile | 12.6 s / 35.7 s | | laptop, RTX 4050 6 GB |
| Cost per 1,000 questions at a paid provider | $0.25 | | estimate from token counts and list prices; actual spend is $0 |

**How far to trust the judge.** The judge (granite4.1:8b) is from a different model family than the generator. I checked 20 of its verdicts without seeing them, half of them "good" and half "bad". We agreed on 16 (80%, interval 58–92%, Cohen's kappa 0.6). In all 4 disagreements the judge was stricter than I was, so the scores above are more likely too low than too high. 20 verdicts are too few to say more than that.

**What goes wrong.** None of the 7 questions with incomplete evidence in the top 5 was answered correctly. Of the 30 with complete evidence, 20 were. So both retrieval and generation lose answers.

**Deviation checker, naive baseline.** One plain prompt, 15 cases: precision 0.19, recall 0.44, and false alarms on all 3 cases without any deviation. The agent has to beat this.
