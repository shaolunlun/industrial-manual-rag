# Industrial Manual RAG: guide for Claude Code sessions

A RAG assistant over public industrial safety procedures and equipment manuals:
1. answers questions with **document + page citations**, and refuses when the corpus doesn't contain the answer;
2. a LangGraph agent tool flags **reordered / merged / skipped** steps in a described procedure, compared with the documented one;
3. an **evaluation suite** (the owner's top priority).

This is an interview portfolio project. The owner must be able to explain every design decision, so explain choices, alternatives and trade-offs as you go. The full original brief is in `notes/PROJECT_BRIEF.md` (local only, gitignored). Read it at the start of a new phase.

## Working agreement
- Work **one phase at a time** (phase list below). At the end of each phase:
  1. make the git commit for the phase;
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
- AutomationDirect manuals are copyrighted (free download): local use only, never redistributed.
- Gitignored: `.env`, `data/raw/`, `data/processed/`, `data/index/`, `data/cache/`, `notes/`, `.venv/`.

## Environment
- Windows 11, PowerShell. Project lives at `C:\Users\shaol\dev\industrial-rag`. It was moved out of OneDrive to avoid sync locks and uploading `.env`.
- Python 3.12 via **uv** (`uv sync`, `uv add <pkg>`, `uv run ...`). Add dependencies in the phase that first needs them. uv was installed with winget; if `uv` isn't found (the shell started before PATH was updated), prepend `C:\Users\shaol\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe` to PATH. `python` on PATH is the Microsoft Store alias: always use `uv run python`.
- Hardware: Intel Core Ultra 7 155H, 16 GB RAM, NVIDIA RTX 4050 Laptop GPU with **6 GB VRAM**. Keep the GPU for Ollama; run sentence-transformers on CPU unless measured otherwise.
- Ollama models: `qwen3:8b` (generator; pass `think: false`) and `granite4.1:8b` (judge; a different model family, to reduce self-preference bias). Both 8B models only partly fit in 6 GB VRAM. Measured with `scripts/smoke_test_llm.py`: 60–70% on GPU, 10–15 output tok/s, ~700–900 prompt tok/s at a 4k–8k context. The two can't share the GPU, so evaluation runs all generation first, then all judging.
- Ollama's `/v1` endpoint ignores `num_ctx` and loads models with 4096 tokens here, then cuts longer prompts with no error. So the generator is `qwen3-8b-rag` = qwen3:8b + `num_ctx 8192`, built from `ollama/qwen3-8b-rag.Modelfile`. The judge needs the same treatment in Phase 4. `llm.py` raises `PromptTruncated` if it happens anyway. Thinking is turned off with `reasoning_effort: "none"`.
- Docker is not installed yet (needed in Phase 7).

## Repo layout
`data/` (sources.yaml + lock committed; raw/processed/index/cache gitignored; `eval/` committed) · `src/rag/` (ingest, chunk, embed, retrieve, generate, llm, agent, evaluate) · `api/main.py` · `app/streamlit_app.py` · `experiments/configs|results/` (every run's config + results, committed) · `scripts/` · `tests/` · `notes/` (gitignored study notes) · `.claude/agents/phase-logger.md`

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
- Decide in Phase 4, before any ablation: split into dev (choose configs) and test (final numbers), stratified by type, so the best config isn't picked and reported on the same questions.
- The untouched LLM draft is in `notes/phase-03-draft/` (local only), to show what the review changed.

## Phases and status
- [x] 0. Setup: git + .gitignore, uv, .env check, hardware check + Ollama models, phase-logger, corpus (12 PDFs, 397 pages)
- [x] 1. Ingestion: PyMuPDF parsing with page numbers + cleaning, structure-aware chunks at 128/256/512 tokens, 21 tests
- [x] 2. Baseline RAG: embed, retrieve top-k, generate with citations + refusals (local model); try 5 questions interactively
- [x] 3. Evaluation set: 90 approved questions (75 answerable, 15 unanswerable; 10 written by the owner) + 15 deviation cases
- [ ] 4. Evaluation harness + baseline: hit@k, MRR, judge faithfulness/correctness (+20 hand-checked verdicts, agreement rate), citation accuracy, refusal accuracy, deviation P/R per type, latency p50/p95, paid-plan cost per query
- [ ] 5. Ablations: chunk size (≥3), embedding model (2), dense/BM25/hybrid, ± reranker, top-k, Ollama vs Groq; pick best config
- [ ] 6. Deviation agent in LangGraph (tools: retrieve procedure, align steps, classify deviations) + its evaluation
- [ ] 7. FastAPI (/ask, /check_procedure), Docker, Streamlit UI
- [ ] 8. README for recruiters (architecture, results table, best/worst configs, failures, limitations, how to run), tests, cleanup, 2 resume bullets (real numbers), final `notes/00-project-overview.md`
