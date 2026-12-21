# Industrial Manual RAG: guide for Claude Code sessions

A RAG assistant over public industrial safety procedures and equipment manuals:
1. answers questions with **document + page citations**, and refuses when the corpus doesn't contain the answer;
2. a LangGraph agent tool flags **reordered / merged / skipped** steps in a described procedure, compared with the documented one;
3. an **evaluation suite** (the owner's top priority).

This is an interview portfolio project. The owner must be able to explain every design decision, so explain choices, alternatives and trade-offs as you go. The full original brief is in `notes/PROJECT_BRIEF.md` (local only, gitignored). Read it at the start of a new phase.

## Working agreement
- Work **one phase at a time** (phase list below). At the end of each phase:
  1. make the git commit for the phase. **No `Co-Authored-By: Claude` line or any Claude attribution** in commits or PRs (owner's rule; old commits were rewritten to remove it). Never push: that is the owner's call;
  2. invoke the `phase-logger` subagent with a self-contained brief (what was done, decisions and alternatives, every problem hit including fixes and owner-requested changes, key numbers). It cannot see the chat;
  3. show a 3-line summary of the notes and the file path, then **stop and wait for "next"**.
- If something is ambiguous, ask; don't guess.
- **Real numbers only.** Never write placeholders that look like results.
- Core RAG (parse → chunk → embed → retrieve → generate) stays **plain Python**. LangGraph is only for the agent layer.

## Zero-spend rules
- No paid endpoints and nothing that needs a credit card.
- LLM access goes through an OpenAI-compatible client configured from `.env` (base URL, model, key), so switching provider means changing config, not code. See `.env.example`.
- Default LLM: local Ollama. Groq free tier is only for small comparison runs: cache every response, retry with backoff on 429, keep a daily request counter that stops before the free limit, and **ask the owner before any run of more than ~100 Groq calls**.
- **Never print, log or commit `GROQ_API_KEY`** or any part of `.env`. To check it, run `uv run python scripts/check_env.py`, which reports presence, length and prefix only.
- Embeddings and reranking run locally (sentence-transformers).

## Data rules
- Public documents only. Corpus: `data/sources.yaml`. Downloads go to `data/raw/` (gitignored) via `uv run python scripts/download_corpus.py`, which verifies against `data/sources.lock.json` (sha256, pages). **Never commit PDFs.**
- AutomationDirect manuals are copyrighted (free download): local use only, never redistributed. One exception, approved by the owner in Phase 5: the retrieved excerpts may be sent to Groq for evaluation runs. Never upload whole manuals.
- Saved answer/judge logs must not keep AutomationDirect text: after any new evaluation run, run `uv run python scripts/redact_results.py` before committing (`tests/test_redact.py` fails otherwise, where the parsed manuals exist). Full logs stay local in `data/cache/results_full/`. The history was rewritten on 2026-12-21 to remove such text (see `experiments/commit_map.md`); backup of the old history: `data/cache/backup/before-redaction-2026-12-21.bundle`. `data/eval/` keeps its short evidence quotes and procedure steps (about 2% of the manuals' words, owner's decision).
- Gitignored: `.env`, `data/raw/`, `data/processed/`, `data/index/`, `data/cache/`, `notes/`, `.venv/`.

## Environment
- Windows 11, PowerShell. Project lives at `C:\Users\shaol\dev\industrial-rag`. It was moved out of OneDrive to avoid sync locks and uploading `.env`.
- Python 3.12 via **uv** (`uv sync`, `uv add <pkg>`, `uv run ...`). Add dependencies in the phase that first needs them. uv was installed with winget; if `uv` isn't found (the shell started before PATH was updated), prepend `C:\Users\shaol\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe` to PATH. `python` on PATH is the Microsoft Store alias: always use `uv run python`.
- Hardware: Intel Core Ultra 7 155H, 16 GB RAM, NVIDIA RTX 4050 Laptop GPU with **6 GB VRAM**. Keep the GPU for Ollama; run sentence-transformers on CPU unless measured otherwise.
- Ollama models: `qwen3:8b` (generator; pass `think: false`) and `granite4.1:8b` (judge; a different model family, to reduce self-preference bias). Both 8B models only partly fit in 6 GB VRAM. Measured with `scripts/smoke_test_llm.py`: 60–70% on GPU, 10–15 output tok/s, ~700–900 prompt tok/s at a 4k–8k context. The two can't share the GPU, so evaluation runs all generation first, then all judging.
- Ollama's `/v1` endpoint ignores `num_ctx` and loads models with 4096 tokens here, then cuts longer prompts with no error. So the generator is `qwen3-8b-rag` = qwen3:8b + `num_ctx 8192`, built from `ollama/qwen3-8b-rag.Modelfile`. The judge is `granite4.1-8b-judge`, built the same way. `llm.py` raises `PromptTruncated` if it happens anyway. Thinking is turned off with `reasoning_effort: "none"`.
- Docker Desktop 29.10 on WSL2 (installed in Phase 7). A shell started before the install doesn't see `docker`: prepend `C:\Program Files\Docker\Docker\resources\bin` to PATH.

## Repo layout
`data/` (sources.yaml + lock committed; raw/processed/index/cache gitignored; `eval/` committed) · `src/rag/` (ingest, chunk, embed, retrieve, generate, llm, agent, evaluate, judge, compare, deviation) · `api/main.py` · `app/streamlit_app.py` + `app/app_pages/` · `Dockerfile`, `docker-compose.yml` · `experiments/configs|results/` (every run's config + results, committed) · `scripts/` · `tests/` · `notes/` (gitignored study notes) · `.claude/agents/phase-logger.md`

## Ingestion facts later phases rely on
- Run: `uv run python -m rag.ingest` → `uv run python -m rag.chunk` → `uv run python scripts/check_ingestion.py`. Look at chunks with `scripts/show_chunks.py "phrase" --doc <id>`.
- `page` = 1-based PDF page (the id used for evaluation and `#page=N` links); `label` = the number printed on the page (shown to people). They differ in the OSHA booklets.
- Chunks may cross pages; `Chunk.spans` says which characters come from which page, so citations stay page-exact.
- Chunk sizes count tokens incl. [CLS]/[SEP]. bge-small truncates at 512 and MiniLM at 256, so MiniLM can't be compared fairly on 512-token chunks.
- The OSHA booklets share near-identical boilerplate (help, VPP, consultation): such questions have several correct source pages. Avoid them in the evaluation set or list every valid page.
- Known limits: the OSHA 3138 flowchart (PDF p.7) loses its arrows; GS20 warnings CE1–CE3 (p. 6–8) are in reading order, not grouped as records; multi-line formulas (CLICK p. 3–32) come out flattened; text inside images is not read.

## Baseline RAG facts later phases rely on
- Build: `uv run python -m rag.embed` (re-run after every `rag.chunk`; a stale index refuses to load). Ask: `uv run python -m rag.generate ["question"]`. Answers are logged to `data/cache/asked.jsonl`.
- Baseline config: 256/32 chunks, bge-small, FAISS exact cosine search, top 5, `MIN_SCORE` 0.60, temperature 0.
- The model cites source numbers; each source is one page of one chunk, and code maps numbers to pages.
- Refusal reasons: `low_score`, `not_in_sources`, `uncited`. `MIN_SCORE` only stops clearly off-topic questions: near misses score as high as answerable ones.
- Temperature 0 is not fully repeatable: the same prompt gave identical answers within a session but different wording in another one. Save every evaluated answer, and don't read meaning into tiny score differences.
- Don't tune prompt or retrieval before the Phase 4 harness exists. Known failures, all with valid citations (good candidates for the Phase 3 set):
  - retrieval: "What does ocA mean?" is answered wrongly; the chunk that defines it ranks 16th, below the tail of the same table record.
  - retrieval + generation: "steps of a job hazard analysis" gives 10 made-up steps; the manual has 5, and the chunk with steps 2–3 ranks 10th.
  - generation: the attendant's duties (confined spaces) come back as 7 of 9, and the tagout question misses the "added safety measure", although both were in the sources.
  - lost condition: the GS20 "factory reset" answer is really the forgotten-password procedure.

## Evaluation set (Phase 3)
- Format and deviation definitions: `data/eval/README.md`. Review app: `uv run streamlit run scripts/review_eval.py`. Validate after every edit: `uv run python scripts/check_eval_set.py`.
- Only entries with `status: approved` count. `author` and `edited` record what the owner wrote or changed: report those numbers honestly, never mark a drafted question as the owner's.
- Evidence with the same `part` = alternative pages; different parts = all needed.
- The owner's 10 questions (q083–q092) keep their wording, typos included; their answers were drafted by Claude (`answer_author`). Report them separately too: they are vaguer than the drafted ones, which share words with the manuals.
- `data/eval/splits.json`: dev (44) for choosing configs, test (46) for final numbers, stratified by type and author. Both allowed test runs were made at the end of Phase 5: **never run or tune on test again**. Questions tried in Phase 2 were forced into dev.
- The untouched LLM draft is in `notes/phase-03-draft/` (local only), to show what the review changed.

## Evaluation harness (Phase 4)
- Run: `uv run python -m rag.evaluate <config>` (config = file in `experiments/configs/`). It generates everything, then judges, then reports; it saves after every question and resumes. Recompute numbers only: `--steps report`. Results: `experiments/results/<config>/<split>/`, with chunk ids instead of source text.
- A new setting = a new config file with a new name; the harness refuses to mix two configs in one folder.
- Retrieval: `hit@k`/`all@k` need the chunk to contain the evidence quote (one part / all parts); `page@k` only needs the right page. Every quote fits inside one chunk at all 3 sizes, so sizes compare fairly.
- Judge: small yes/no checks (`src/rag/judge.py`), replies cached in `data/cache/judge/`. A claim is the text up to its citation. Code handles exact things: the judge's quote must really be in the source, and numbers in a claim must be in the source or question.
- "Correct" = all key points present and no contradiction; a refused answerable question scores 0.
- After any change to the judge, run `scripts/check_judge.py` (cases with known verdicts), delete the config's `judgements.jsonl` and judge every config again: verdicts from different judge versions don't compare.
- Judge vs owner, 20 blind verdicts balanced good/bad: 80% agreement, kappa 0.6; in all 4 disagreements the judge was stricter. Don't tune the judge on these 20: they are its only independent test.
- Known judge weaknesses: rejects numbers the answer calculated correctly (q059: 390 VDC); sometimes calls a matching answer a contradiction (q034).
- Baseline dev: hit@5 0.865, all@5 0.811, MRR 0.748, correct 0.541 (20/37), faithful 0.933, citations 0.867, refused 6/7. With 37 questions, a difference of 2–3 questions between configs is noise: compare question by question (paired), not just the averages.
- Use `python -u` for long runs. A full dev run takes about 1 hour on this laptop (10 min generating; ~250 judge calls at ~11 s each, estimated); closing the lid pauses it.
- Deviation baseline (one naive prompt, Phase 4, the 15 cases now in test): precision 0.189, recall 0.438, false alarms on 3 of 3 clean cases. Superseded by the Phase 6 runs below.

## Ablations (Phase 5)
- Results: `experiments/results/table.md`, rebuilt with `uv run python -m rag.compare table`. Search only: `rag.compare search --show`. Two configs question by question: `rag.compare answers A B [--split test]`.
- **The test split has been used (2026-12-17, code now `5cf0644`, recorded in result files as `8d1ff0d`: see `experiments/commit_map.md`): one run for the baseline, one for the chosen config. Don't run it again, and don't change anything because of individual test questions.**
- Search on dev (30 setups, 37 questions): all within a few questions of each other. 128-token chunks are worst; 256 and 512 are equal at equal text; bge-base is no better than bge-small; the reranker helps a little on average and costs 1.2-2.6 s on CPU. Best: hybrid-small-512.
- Chosen on dev by the rule fixed beforehand (a more complex setup needs at least 4 more correct answers): `dense-small-512-k5`, 27/37 against 20/37, p = 0.09.
- **On test the gain disappeared: 22/38 against 24/38 for the baseline (4 won, 6 lost, p = 0.75)**, with 4 wrong refusals against 1 and 62% higher cost. Never quote the dev gain without this.
- **Default for the app and the agent: the baseline** (dense, bge-small, 256/32, top 5, original prompt, local model). Decided after the test run: no measurable difference in correctness, but simpler, cheaper and fewer wrong refusals.
- Best search is not best answers: hybrid-512-k5 found the most evidence (35/37) but gave 25 correct answers. The second prompt (`prompt: careful`) showed no benefit and is not used.
- Groq (dev only, same search and prompt): gpt-oss-20b 28/37, gpt-oss-120b 27/37, local 27/37: no measurable difference in correctness, about 10 times faster. 86 requests used.
- The consistency check of the judge often sees contradictions that aren't there (q044, q054). Report the count with all key points present next to "correct".
- The owner's own questions do badly in every setup (test: 1/5 baseline, 0/5 chosen). They are short and vague; so are real questions.
- Repeating the baseline gave word-for-word the same 44 answers. Latency did change (p50 12.6 s, then 6.4 s), so only compare latencies of runs made right after each other.
- gpt-oss cites as 【3】; `generate.py` rewrites that to [3].
- Hosted calls (`llm.py`): replies cached in `data/cache/hosted/`, counted in `data/cache/hosted_requests.json`, stopped at 90 a day. Groq's free limit: 100 requests a day and 8,000 tokens a minute per model.

## Deviation agent (Phase 6)
- `rag.agent.check_procedure(described, task="", procedure=None)`: the tool for the API/UI. LangGraph graph: find_procedure (embedding shortlist of 3 from `procedures.jsonl` + LLM picks one or "none") → align (LLM: which steps each action performs) → classify (**plain code**: skipped = no action covers it; merged = one action covers 2+; reordered = outside the longest increasing subsequence of first occurrences) → optional re-check (off by default). Returns deviations with explanations and pages.
- Run: `uv run python -m rag.deviation <method> [--split dev]`; methods single_prompt, strong_prompt, agent_given(_recheck), agent(_recheck). Results: `experiments/results/deviation/<method>/<split>/`; table section in `table.md`.
- Deviation cases have a `split`: dev d16–d35 (drafted, approved; 3 with `procedure: null`), test d01–d15 + the owner's d36–d44. `expected_author: claude` = the owner wrote the case but the label is Claude's proposal (owner's label in `notes`). Only 3 types exist; the owner also wanted incomplete / split / unclear (limit of the scheme).
- **The deviation test split was used once (2026-12-21, code now `f82397a`, recorded in result files as `0e52c09`: see `experiments/commit_map.md`): all 6 methods. Don't run or tune on it again.**
- Test (24 cases): one prompt 4/24 exactly right (P 0.18 / R 0.50, false alarms on 7 of 9 clean cases); strong prompt 5/24; agent given the procedure 20/24 (P 0.70 / R 0.80, 1 of 9; +16/−0 vs one prompt, p = 3e-5); agent end to end 19/24 (procedure found 23/24). Unlike Phase 5, the dev gain held on test. The gain comes from code classifying; the stronger prompt with the same rules barely helps.
- Re-check: dev fixed 2 / broke 3, test 0 / 2: stays off. Two chooser variants (name equipment first; yes/no per candidate) were no better on dev and were dropped.
- Known weaknesses: over-merging (merged precision 0.33 on test: the aligner gives one action two steps, d12, d13, d07); "no procedure" recognised in only 1 of 3 dev cases (forklift battery → CLICK battery), and test has no such cases; d05 matched to the wrong LOTO procedure. The UI should show which procedure was used and let the user choose it.
- Owner's test cases: 8/9 exactly right, but 6 of the 9 are clean; the miss is the ambiguous d42.

## Serving (Phase 7)
- API: `uv run uvicorn api.main:app --port 8000` (docs at /docs): `GET /health`, `POST /ask`, `GET /procedures`, `POST /check_procedure` (optional `procedure_id` overrides the agent's choice). Serves the Phase 5 default (baseline). Plain `def` endpoints (worker threads); models load once in `lifespan`. LLM failures map to 503 (Ollama down), 429 (Groq daily limit), 500 (prompt cut).
- UI: `uv run streamlit run app/streamlit_app.py` (API_URL env, default localhost:8000). Talks to the API over HTTP only (`app/api_client.py`), no `rag` imports; pages in `app/app_pages/` (ask, check). Shows which procedure was used and lets the user pick one.
- Docker: `docker compose up --build` → UI http://localhost:8501, API http://localhost:8000. One Dockerfile, targets `api` (2.89 GB: CPU torch 0.8 GB) and `ui` (0.88 GB). Images hold code + packages + bge-small weights only (`allow_patterns`, offline at runtime); `data/processed`, `data/index`, `data/eval` are mounted **read-only** (AutomationDirect text never in an image); `.env` is not passed in. Ollama stays on the host: `host.docker.internal:11434`.
- torch: Linux (Docker) takes `torch==2.15.*` from the PyTorch CPU index (`[tool.uv.sources]`), Windows from PyPI; the PyPI Linux build added ~3 GB of CUDA libraries.
- Bug found in Docker: `LLMConfig.hosted` treated `host.docker.internal` as hosted, so every Ollama call went through the Groq path (daily counter, cache, no retries); it surfaced as a write error on the read-only mount. Fixed + tested.
- Tests: `tests/test_api.py` (fake retriever/LLM, no Ollama) and `tests/test_ui.py` (Streamlit AppTest with patched `api_client`); 121 tests in all. `.claude/launch.json` has `api`, `ui` and `ui-check` (agent API on 8765) configs.
- Measured in the container: first `/ask` after a reboot 213 s (Ollama loading the model); `/check_procedure` 18–20 s, 2 LLM calls.

## Wrap-up (Phase 8)
- `README.md` is for recruiters: headline numbers come from the **test** split only; dev numbers are labelled as dev. Every number in it was checked against `table.md`, the `summary.json` files or the phase notes. Keep it that way after any change.
- `tests/test_results.py` rebuilds `table.md` from the saved runs and fails if they differ (run `uv run python -m rag.compare table` after changing a summary), and checks the exact McNemar test. 129 tests in all.
- No Makefile (the brief listed one): `make` isn't installed on this Windows setup; the README lists the `uv run` commands instead.
- Owner questions on test: baseline 1/5, chosen 0/5 (the Phase 5 notes had them swapped; the result files are right).
- README screenshots: `docs/screenshots/` (ask, check), made by `uv run --with playwright python scripts/screenshot_ui.py` against a running UI (drives the installed Edge; playwright is not a project dependency). They re-run the model, so look at the images before committing. Both examples use the OSHA lockout booklet only (no AutomationDirect text in images).
- Resume bullets: `notes/resume-bullets.md`. Project pitch + likely questions: `notes/00-project-overview.md`.

## Phases and status
- [x] 0. Setup: git + .gitignore, uv, .env check, hardware check + Ollama models, phase-logger, corpus (12 PDFs, 397 pages)
- [x] 1. Ingestion: PyMuPDF parsing with page numbers + cleaning, structure-aware chunks at 128/256/512 tokens, 21 tests
- [x] 2. Baseline RAG: embed, retrieve top-k, generate with citations + refusals (local model); try 5 questions interactively
- [x] 3. Evaluation set: 90 approved questions (75 answerable, 15 unanswerable; 10 written by the owner) + 15 deviation cases
- [x] 4. Evaluation harness + baseline (dev split; test still untouched): hit@k, MRR, judge faithfulness/correctness (+20 hand-checked verdicts, agreement rate), citation accuracy, refusal accuracy, deviation P/R per type, latency p50/p95, paid-plan cost per query
- [x] 5. Ablations: 30 search setups, 4 judged local configs, 2 Groq models, final test run. The best dev config did not beat the baseline on test
- [x] 6. Deviation agent in LangGraph: find procedure, align (LLM), classify (code); 20 new dev cases + 9 owner test cases; one test run: 20/24 vs 4/24 for one prompt
- [x] 7. FastAPI (/ask, /check_procedure, /procedures, /health), Streamlit UI over the API, Docker compose (data mounted read-only, Ollama on the host)
- [x] 8. README for recruiters (architecture, results table, best/worst configs, failures, limitations, how to run), tests, cleanup, 2 resume bullets (real numbers), final `notes/00-project-overview.md`
