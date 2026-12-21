# Old → new commit hashes

On 2026-12-21 every commit message was rewritten to remove a `Co-Authored-By: Claude` line (owner's request, before the first push). Only the messages changed: each new commit has exactly the same files, author and dates as the old one (checked by comparing their git trees). Result files (`run.json`, `summary.json`) and notes written before that day record the **old** hashes; look them up here.

| Old | New | Commit |
|---|---|---|
| `c81805a` | `defeb1a` | Phase 0: project setup, corpus sources, local LLM smoke test |
| `a57cf0a` | `6761c0b` | CLAUDE.md: note uv location and Store python alias for new sessions |
| `23e7794` | `c1c1d21` | Phase 1: PDF ingestion and structure-aware chunking |
| `9466eb8` | `844c73a` | Ingestion: don't turn the current symbol "I" in formulas into a bullet |
| `e3f9eee` | `5a41c31` | Phase 2: baseline RAG with page citations and refusals |
| `c73e03e` | `901d437` | Phase 3: evaluation set of 90 questions and 15 procedure-deviation cases |
| `2c8840d` | `7fa3ad5` | Phase 4: evaluation harness and baseline results, with a dev/test split |
| `8d1ff0d` | `e4559e7` | Phase 5 (part 1): search, prompt and model ablations on dev; setup frozen before the final test |
| `7a92d77` | `3d4d626` | Phase 5 (part 2): local vs Groq, and the final test run |
| `d3f248e` | `5416124` | Keep the baseline as the default setup after the final test |
| `0e52c09` | `d42f4a9` | Phase 6 (part 1): deviation agent in LangGraph, tuned on new dev cases; setup frozen before the test run |
| `8979bfe` | `0d6f22f` | Phase 6 (part 2): final test run of the deviation checkers |
