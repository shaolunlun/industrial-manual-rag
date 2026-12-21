# Commit hashes: original → now

The history was rewritten twice on 2026-12-21, before the first push:

1. **Messages:** every commit message lost a `Co-Authored-By: Claude` line (owner's request). Files, authors and dates unchanged (checked by comparing git trees).
2. **AutomationDirect text:** the saved answer and judge logs (`answers.jsonl`, `judgements.jsonl`, `judge_check*.json`) quoted the copyrighted AutomationDirect manuals. In every commit, their text fields for questions on those manuals, and any other string copying 8+ words from them, were replaced by `[removed: AutomationDirect manual text]` with `scripts/redact_results.py`. Nothing outside `experiments/results/` changed, nor any id, verdict, number, author, date or message, and every `summary.json` recomputes byte for byte from the redacted logs. Commits before Phase 4 had no logs and kept their hashes.

Result files (`run.json`, `summary.json`, deviation `config.json`) and notes written before that day record the **original** hashes; look them up here.

| Original | After rewrite 1 | Now | Commit |
|---|---|---|---|
| `c81805a` | `defeb1a` | `defeb1a` | Phase 0: project setup, corpus sources, local LLM smoke test |
| `a57cf0a` | `6761c0b` | `6761c0b` | CLAUDE.md: note uv location and Store python alias for new sessions |
| `23e7794` | `c1c1d21` | `c1c1d21` | Phase 1: PDF ingestion and structure-aware chunking |
| `9466eb8` | `844c73a` | `844c73a` | Ingestion: don't turn the current symbol "I" in formulas into a bullet |
| `e3f9eee` | `5a41c31` | `5a41c31` | Phase 2: baseline RAG with page citations and refusals |
| `c73e03e` | `901d437` | `901d437` | Phase 3: evaluation set of 90 questions and 15 procedure-deviation cases |
| `2c8840d` | `7fa3ad5` | `994a421` | Phase 4: evaluation harness and baseline results, with a dev/test split |
| `8d1ff0d` | `e4559e7` | `5cf0644` | Phase 5 (part 1): search, prompt and model ablations on dev; setup frozen before the final test |
| `7a92d77` | `3d4d626` | `4053afe` | Phase 5 (part 2): local vs Groq, and the final test run |
| `d3f248e` | `5416124` | `c11f0f3` | Keep the baseline as the default setup after the final test |
| `0e52c09` | `d42f4a9` | `f82397a` | Phase 6 (part 1): deviation agent in LangGraph, tuned on new dev cases; setup frozen before the test run |
| `8979bfe` | `0d6f22f` | `813d0ae` | Phase 6 (part 2): final test run of the deviation checkers |
| | `91b8d21` | `ba1b35a` | Record old -> new commit hashes after removing co-author lines from messages |
| | `f5366d5` | `3a722d5` | Phase 7: FastAPI service, Streamlit UI over the API, Docker compose |
| | `08a9305` | `cc5c091` | Phase 8: README for recruiters, results-table test, cleanup |
| | `cd86e60` | `37893b6` | README: screenshots of the UI (ask and procedure check), with the script that makes them |
