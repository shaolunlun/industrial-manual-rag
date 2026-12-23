# Industrial Manual RAG Assistant

An assistant for industrial safety procedures and equipment manuals, built to be **measured**, not just demoed. It:

1. **answers technician questions with document + page citations**, and refuses when the manuals don't contain the answer;
2. **checks a described procedure** ("this is what I did") against the documented one and flags steps that were **skipped, merged or reordered**;
3. comes with an **evaluation suite**: 90 reviewed questions, 44 procedure-deviation cases, an LLM judge checked against human verdicts, and a dev/test split that was respected.

Everything runs on a laptop (RTX 4050, 6 GB VRAM) with a local model. Actual spend: $0.

Built with Claude Code as a coding assistant. I set the scope, reviewed the evaluation questions and hand-labelled the judge check.

**Headline results**, on held-out test questions that were run once, after every choice had been made on separate dev questions:

| | Result |
|---|---|
| Questions answered fully correctly | **24 of 38** (63%, 95% interval 47–77%) |
| Answer claims supported by the retrieved text | **98.2%** of 114 claims |
| Citations that point at a page supporting the claim | **93.0%** of 114 |
| Unanswerable questions refused / answerable questions wrongly refused | **6 of 8** / **1 of 38** |
| Deviation checker, every flag exactly right | **19 of 24** cases for the agent, against **4 of 24** for a single prompt (p = 6 × 10⁻⁵) |
| False alarms on procedures done correctly | **1 of 9** for the agent, **7 of 9** for a single prompt |
| LLM judge vs my own blind verdicts | 80% agreement on 20 verdicts (Cohen's kappa 0.6) |

The most useful result was a negative one: the configuration that won clearly on dev (27 vs 20 of 37 correct) **lost on test** (22 vs 24 of 38). So the app ships the simpler baseline. [Details below.](#the-best-dev-configuration-did-not-hold-on-test)


<p align="center">
  <img src="docs/screenshots/ask.png" width="49%" alt="Ask the manuals: a lockout question answered in four steps, citing the OSHA lockout booklet, page 15, with the cited passage opened below the answer">
  <img src="docs/screenshots/check.png" width="49%" alt="Check a procedure: five technician actions compared with the OSHA lockout procedure; step 5, releasing stored energy, is flagged as skipped and step 3, isolating the machine, as out of order">
</p>

*Left: an answer with its citation opened, so the reader can check the claim against the page. Right: a lockout with two planted mistakes (stored energy never released; the switch opened after the lock went on), both flagged, with the procedure found by the checker. Both are from the Docker setup on the local model; the right one took 18.8 s and 2 LLM calls. One run of each, not a benchmark: the checker is exactly right on 19 of 24 test cases, not all.*

---

## Why this project

During an internship I designed a labelling scheme that maps technician videos to written procedures and tags step deviations (reordered, merged, skipped). This is a public, personal version of that idea, built only from public documents. The question I wanted to answer honestly was not "can an LLM do this?" but "**how often is it right, and how would I know?**"

## Corpus

12 PDFs, 397 pages, chosen for real step-by-step procedures:

- **6 OSHA booklets** (public domain): lockout/tagout, machine guarding and amputations, job hazard analysis, confined spaces, electrical hazards, a lockout/tagout bulletin.
- **6 chapters of AutomationDirect manuals**: the CLICK PLC (installation and wiring, maintenance, troubleshooting) and the GS20 AC drive (keypad and quick start, troubleshooting, Safe Torque Off). These are copyrighted free downloads: the repo holds their URLs and checksums ([`data/sources.yaml`](data/sources.yaml), [`data/sources.lock.json`](data/sources.lock.json)), and the evaluation set quotes a sentence or less from them as evidence. In the saved answer and judge logs, their text is replaced by a marker ([`scripts/redact_results.py`](scripts/redact_results.py); a test checks it). No number depends on that text. The manuals' text is never baked into a Docker image.

## Architecture

```mermaid
flowchart TB
  subgraph build["1. Built once, offline"]
    direction LR
    PDF["12 PDFs<br/>397 pages"] --> ING["ingest.py<br/>PyMuPDF, headers and<br/>footers removed, tables<br/>kept as records"]
    ING --> CH["chunk.py<br/>256-token chunks of whole<br/>sentences, steps, table rows,<br/>with page spans"]
    CH --> EMB["embed.py<br/>bge-small embeddings,<br/>FAISS exact search"]
  end

  subgraph serve["2. Serving"]
    direction LR
    UI["Streamlit UI"] -- HTTP --> API["FastAPI<br/>/ask, /check_procedure,<br/>/procedures, /health"]
  end

  subgraph rag["3. Question answering: plain Python"]
    direction LR
    Q["Question"] --> RET["retrieve.py<br/>top 5 chunks<br/>by cosine"]
    RET --> GEN["generate.py<br/>numbered sources to the LLM;<br/>code maps [n] to<br/>document + page"]
    GEN --> REF{"Refuse?<br/>low score,<br/>not in sources,<br/>uncited"}
  end

  subgraph agent["4. Deviation checker: LangGraph"]
    direction LR
    D["Described<br/>actions"] --> FP["find_procedure<br/>embedding shortlist,<br/>LLM picks one or none"]
    FP --> AL["align<br/>LLM: which documented<br/>steps each action does"]
    AL --> CL["classify<br/>plain code: skipped,<br/>merged, reordered"]
  end

  LLM[("Ollama on the host GPU: qwen3:8b,<br/>or any OpenAI-compatible endpoint")]

  build ~~~ serve
  build -- "index" --> rag
  serve -- "/ask" --> rag
  rag ~~~ agent
  serve -- "/check_procedure" --> agent
  rag -.-> LLM
  agent -.-> LLM
```

Design choices I would defend in an interview (each is explained in the code and was measured where possible):

- **The core pipeline is plain Python, no framework.** Every step can be swapped for an ablation and explained line by line. LangGraph is used only where there is a real multi-step flow: the deviation agent.
- **The model cites source numbers, never page numbers.** Code maps `[3]` to a document and page, so a citation can point at the wrong source but never at a page that doesn't exist. Chunks keep character-level page spans, so a chunk that crosses a page break still cites the right page.
- **Three refusal checks, not one threshold.** A similarity threshold only catches clearly off-topic questions: a near miss (a Siemens PLC question against a CLICK PLC manual) scores like an answerable one. So the model may also say the sources don't cover it, and answers without a valid citation are withheld.
- **In the deviation checker, the LLM judges meaning and code applies the definitions.** The LLM only says which documented steps each action performs. Plain code then decides: a step no action covers is *skipped*, one action covering two or more steps is *merged*, a step outside the longest increasing sequence is *reordered*. That split is where the gain comes from (below).
- **Provider-agnostic LLM layer.** Every model is reached through an OpenAI-compatible client configured from `.env`, so moving from local Ollama to Groq was a config change. Hosted calls are cached, retried with backoff and stopped by a daily counter below the free limit.

## Evaluation

The evaluation suite came before any tuning: I built the test, then tuned against it.

**The questions.** 90 approved questions over all 12 documents ([`data/eval/questions.jsonl`](data/eval/questions.jsonl)): 75 answerable (fact, list, procedure, troubleshooting, multi-part) and 15 that the manuals can't answer. Each answerable question has a gold answer, separate key points and short verbatim evidence quotes with document and page. A script checks that every quote really is on its page. 80 were drafted by an LLM and reviewed by me; 10 I wrote myself, and these are reported separately because they are harder (below).

**The split.** 44 dev questions to build and choose, 46 test questions run only at the end: once for the baseline, once for the chosen setup. The same for deviation cases: 20 dev cases to build the agent, 24 test cases (including 9 I wrote) run once for all 6 methods.

**The metrics.**

| What | How it's scored |
|---|---|
| Retrieval: hit@k, all@k, MRR@10 | Code: does a retrieved chunk contain the evidence quote (all@k: every required part)? |
| Correctness | LLM judge, small yes/no checks: is each key point present? Does anything contradict the gold answer? Correct = all key points, no contradiction. A refused answerable question scores 0. |
| Faithfulness, citation accuracy | LLM judge per claim (the text up to its citation), against the retrieved text and against the cited source. Code checks the judge's quote really is in the source and that numbers in a claim appear in the source or question. |
| Refusals | Code: unanswerable questions refused, answerable questions wrongly refused. |
| Deviations | Precision and recall per type; a case is *exactly right* when every flag is right and none is missing; false alarms on cases with no deviation. |
| Latency, cost | p50/p95 per question on this laptop; cost per 1,000 queries at Groq's paid list price for the tokens used (actual spend $0). |
| Significance | Configs answer the same questions, so they are compared question by question with an exact McNemar test, not by averages alone. |

**Can the judge be trusted?** The judge (granite4.1:8b) is from a different model family than the generator, to reduce self-preference. It passed 321 of 330 checks with known answers. Then I gave my own verdicts on 20 of its verdicts without seeing them, half "good" and half "bad": we agreed on 16 (80%, interval 58–92%, kappa 0.6). In all 4 disagreements the judge was **stricter** than me, so correctness is more likely under- than over-stated. I did not tune the judge on those 20: they are its only independent test.

### Question answering: final test results

Full table with dev results: [`experiments/results/table.md`](experiments/results/table.md), rebuilt from the saved runs by `uv run python -m rag.compare table` (a test checks it matches).

| Configuration | Correct | vs baseline (won/lost, p) | Faithful claims | Citations right | Unanswerable refused | Wrongly refused | All evidence in top 5 | MRR@10 | Latency p50 / p95 | USD per 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** (dense, bge-small, 256-token chunks, top 5, qwen3:8b) | **24/38** | | 0.982 | 0.930 | 6/8 | 1/38 | 29/38 | 0.604 | 7.4 / 24.6 s | 0.256 |
| dense-small-512-k5 (chosen on dev) | 22/38 | +4 / −6, p = 0.75 | 0.977 | 0.932 | 7/8 | 4/38 | 28/38 | 0.588 | 9.0 / 35.2 s | 0.414 |

### The best dev configuration did not hold on test

I compared 30 search setups on dev (3 chunk sizes × BM25 / dense / hybrid × 2 embedding models × with and without a cross-encoder reranker), then judged full answers for the finalists. The rule for choosing was fixed before the runs: a more complex setup must win by at least 4 more correct answers.

- **On dev**, 512-token chunks with top 5 won: **27 of 37 correct against 20** for the baseline (+10 / −3, p = 0.09).
- **On test**, the same setup got **22 of 38 against 24** (+4 / −6, p = 0.75), with 4 wrong refusals instead of 1 and 62% higher cost.

The dev gain was selection plus noise on 37 questions: with samples this small, a difference of 2–3 questions means nothing. **The app ships the baseline**: no measurable difference in correctness, but simpler, cheaper and with fewer wrong refusals.

### Best and worst configurations

All from dev (37 answerable questions), so read them as rough rankings:

| | Configuration | Result |
|---|---|---|
| Best search | hybrid (BM25 + dense), bge-small, 512-token chunks, top 3 | all evidence found for 33 of 37 at equal amounts of text; 35 of 37 at top 5 |
| Worst search | dense, bge-base, 128-token chunks, top 10 | 27 of 37 at equal text, and 22 of 37 at top 5. 128-token chunks were worst on average (0.78 vs 0.82 all evidence found): they cut procedures apart |
| Best answers | Groq gpt-oss-20b, with dense-small-512-k5 retrieval | 28 of 37 correct, 0.8 s p50, but no measurable difference from the local model with the same retrieval (27 of 37) |
| Worst faithfulness | hybrid retrieval, 512-token chunks | most evidence found (35 of 37), yet only 0.85 of claims faithful vs 0.93–0.98 for dense setups |
| Not worth it | cross-encoder reranker | slightly better on average, but costs 1.2–2.6 s per question on CPU against 0.03 s without |
| Not worth it | bge-base embeddings | no better than bge-small (0.80 vs 0.82 all evidence found, averaged over setups) |

**Best search is not best answers.** The setup that found the most evidence gave fewer correct and less faithful answers than plain dense search: more text in the prompt also means more distractors.

### Deviation checker: final test results

| Checker | Exactly right | vs one prompt (won/lost, p) | Precision / recall | False alarms on clean cases | Procedure found | Latency p50 |
|---|---|---|---|---|---|---|
| one prompt (baseline) | 4/24 | | 0.18 / 0.50 | 7 of 9 | given | 7.2 s |
| one prompt with the same rules, align first | 5/24 | +2 / −1, p = 1 | 0.23 / 0.45 | 7 of 9 | given | 10.5 s |
| agent, given the procedure | **20/24** | +16 / −0, p = 3 × 10⁻⁵ | 0.70 / 0.80 | 1 of 9 | given | 9.6 s |
| **agent, end to end (default)** | **19/24** | +15 / −0, p = 6 × 10⁻⁵ | 0.58 / 0.70 | 1 of 9 | 23 of 24 | 17.6 s |

Writing the rules into a stronger prompt barely helped (5 vs 4). Moving the rules into code did (20 vs 4). An optional LLM "re-check" step fixed 2 and broke 3 cases on dev, and broke 2 on test, so it is off. Unlike the question-answering ablation, **this gain held on test**.

## Failure examples

Real answers from the evaluation runs (the published logs have AutomationDirect text removed, so the quotes below are kept short), all with valid citations, which is exactly why citations alone don't prove an answer is right:

- **Contradicts its own source** (q044, dev). *"Can I put two 16-gauge wires in one CLICK terminal?"* The answer: "Yes, you can… Each terminal connection can accept one 16AWG wire or two 18AWG size wires [1]." The cited sentence says no.
- **Right page, invented steps** (q013, dev). *"What are the steps of a job hazard analysis?"* The manual lists 5 steps. The answer gave 10: three of the manual's, and seven plausible ones that aren't there ("Identify hazards", "Implement hazard controls"), citing the right booklet throughout. Steps 2 and 3 were missing because the chunk that holds them ranked 10th, outside the top 5.
- **Retrieval miss** (q057, dev). *"What does fault code ocA mean on the GS20?"* The answer describes a general over-current fault and says to check for short circuits. The table row that defines ocA (over-current during *acceleration*: check the acceleration time first) ranked 16th, outside the top 5.
- **Should have refused** (q085, dev, one of my own questions). *"Is there any danger when I hear electrical noise coming from the appliances?"* In the CLICK manual, "electrical noise" means interference in the wiring, which you can't hear, and nothing covers noisy appliances. The model answered confidently with grounding advice.
- **Deviation: over-merging** (d12, test). The technician changed a drive parameter and walked away without saving it. The aligner decided "changed the value with the arrows" also covered "press ENTER to save", so the checker reported *merged* instead of *skipped*, missing the one deviation that mattered. Merged is the weakest type (precision 0.33 on test).
- **Deviation: wrong procedure** (d05, test). Temporarily re-energizing equipment during lockout was matched to the plain lockout procedure (shortlist scores 0.60 vs 0.58), so all flags were wrong. The UI therefore shows which procedure was used and lets the user pick another.

## Limitations

- **Small evaluation set.** 37–38 answerable questions per split gives 95% intervals about ±15 points. The set can tell a large effect from none (the deviation agent) but not a small one (the search ablations).
- **The questions are probably easier than real ones.** An LLM drafted 80 of them with the page in front of it, so they share words with the manual. My own 10 questions, shorter and vaguer like real ones, did badly in every setup: 1 of 5 correct on test for the baseline, 0 of 5 for the chosen setup.
- **The judge is imperfect.** 80% agreement on 20 verdicts is a rough check, not a guarantee. Known misses: it rejects numbers that the answer calculated correctly, and sometimes calls a matching answer a contradiction.
- **Temperature 0 is not fully repeatable** across sessions, so every evaluated answer is saved, and tiny score differences mean nothing.
- **Only three deviation types.** Incomplete, split or unclear steps can't be expressed. "No matching procedure" was recognised in only 1 of 3 dev cases, and test has no such case.
- **Text only.** No OCR and no figures: a flowchart loses its arrows, and multi-line formulas come out flattened.
- **Laptop latency.** The 8B model only partly fits in 6 GB of VRAM: p50 7.4 s, p95 24.6 s per answer, and over 3 minutes for the first call after a reboot. On dev, Groq answered in about 1 s with no measurable loss in correctness.

## How to run

Needs [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/), and Docker Desktop for the container setup. Commands are for PowerShell; they work the same in bash.

```powershell
uv sync
Copy-Item .env.example .env    # defaults use local Ollama; a Groq key is only for the comparison runs
```

Build the local models (generator with an 8k context; the judge only for evaluation):

```powershell
ollama pull qwen3:8b
ollama create qwen3-8b-rag -f ollama/qwen3-8b-rag.Modelfile
```

Download the corpus (checked against the sha256 lock file) and build the index (about a minute after the download):

```powershell
uv run python scripts/download_corpus.py
uv run python -m rag.ingest
uv run python -m rag.chunk
uv run python -m rag.embed
```

Ask from the command line:

```powershell
uv run python -m rag.generate "When can tagout be used instead of lockout?"
```

Run the API and UI locally (two terminals), then open http://localhost:8501:

```powershell
uv run uvicorn api.main:app --port 8000
```

```powershell
uv run streamlit run app/streamlit_app.py
```

Or run both in containers (Ollama stays on the host; the data folders are mounted read-only):

```powershell
docker compose up --build
```

Tests (no Ollama or PDFs needed):

```powershell
uv run pytest
```

Reproduce the evaluation (about an hour per config on this laptop; needs the judge model, built like the generator from `ollama/granite4.1-8b-judge.Modelfile`). Rebuilding the results table only reads the saved runs:

```powershell
uv run python -u -m rag.evaluate baseline
```

```powershell
uv run python -m rag.compare table
```

## Repository layout

| Path | What's there |
|---|---|
| [`src/rag/`](src/rag) | `ingest`, `chunk`, `embed`, `retrieve`, `generate`, `llm` (the pipeline); `evaluate`, `judge`, `compare` (the harness); `agent`, `deviation` (the deviation checker and its evaluation) |
| [`api/main.py`](api/main.py) | FastAPI service; models load once at startup |
| [`app/`](app) | Streamlit UI; talks to the API over HTTP only |
| [`data/eval/`](data/eval) | questions, deviation cases, procedure library, dev/test split, and their [format](data/eval/README.md) |
| [`experiments/`](experiments) | every run's config and results; [`table.md`](experiments/results/table.md) is built from them |
| [`scripts/`](scripts) | corpus download, data checks, judge checks, the evaluation review app, README screenshots (`screenshot_ui.py`) |
| [`docs/screenshots/`](docs/screenshots) | the two images above |
| [`tests/`](tests) | 129 tests: parsing, chunking, retrieval, generation, judge scoring, agent, API, UI, results table, redaction |
| `Dockerfile`, `docker-compose.yml` | API image (CPU torch, 2.9 GB) and UI image (0.9 GB) |

Built with Python 3.12, uv, PyMuPDF, sentence-transformers, FAISS, rank-bm25, LangGraph, FastAPI, Streamlit, Docker, Ollama and pytest.
