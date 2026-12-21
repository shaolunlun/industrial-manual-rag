# Evaluation set

| File | One line is |
|---|---|
| `questions.jsonl` | a question, its correct answer and the pages that prove it |
| `deviations.jsonl` | a described sequence of actions and the deviations it should be flagged for |
| `procedures.jsonl` | the documented procedures the deviation cases refer to, in the manual's own words |

Check all three with `uv run python scripts/check_eval_set.py`; review them with
`uv run streamlit run scripts/review_eval.py`.

## Questions

- `type`: `fact`, `list`, `procedure`, `troubleshooting`, `multi_part` (asks two or more things) or `unanswerable`.
- `key_points`: the separate facts a complete answer contains. They let the judge score completeness, not just "sounds right".
- `evidence`: short quotes with `doc_id` and PDF `page`. Entries with the **same `part`** are alternatives (the fact is on several pages, any of them is correct). **Different parts** are all needed for a full answer.
- `unanswerable` questions should be refused. `absent` lists terms that must not occur anywhere in the corpus.
- `author`: `claude` (drafted by an LLM) or `owner` (written by the project owner). The owner's questions keep their original wording, typos included. `answer_author: claude` on them means that the answer and evidence were drafted by an LLM and checked by the owner. `edited`: the owner changed a draft. `status`: `draft`, `approved` or `rejected`. Only approved entries are used for evaluation.

## Deviations

Each line in `described` is one action the technician took. Step numbers refer to the documented procedure.

- **skipped**: a documented step was not done.
- **merged**: two or more documented steps were done as one action.
- **reordered**: a step was done at the wrong point. `steps` lists the step that moved; if two neighbouring steps swapped places, either could be the one that moved, so both are listed.
- Extra actions that the procedure doesn't mention are not deviations.
- A step done across two actions (lock in one line, tag in the next) is not a deviation. A step
  counts as done when an action does what it says, even if the description leaves out a detail.
- For a reorder, a step's position is the first action that does (part of) it.
- A checklist without a required order (`"ordered": false`) can't have reordered steps.
- `procedure: null`: the actions belong to no procedure in the library. The checker should say so
  and flag nothing.
- `split`: `dev` (d16–d35, drafted for building the Phase 6 agent) or `test` (d01–d15 and the
  owner's d36–d44, run once at the end).
- `expected_author: claude` on an owner's case: the owner wrote the actions and a label that is
  not one of the three types (or used the wrong step number); the label shown was proposed by
  Claude and accepted by the owner, and `notes` keeps the owner's original label.

Only three types exist. When writing cases, the owner also wanted *incomplete step*, *step split
into two* and *unclear* (d40, d41, d43). They are kept in `notes`, counted as done here, and named
as a limit of the scheme.

## Split

`splits.json` (made once by `scripts/make_split.py`, seed 42) divides the questions by type and author into `dev` (44, used to choose settings) and `test` (46, used only for the final numbers). Questions that had been tried while building the baseline were put in `dev` on purpose.

## Known limits

- The drafts were written by an LLM that had the source page in front of it. That makes questions easier than real ones, because they tend to share words with the manual. Rephrasing and owner-written questions reduce this; they don't remove it.
- Alternative pages were found with keyword search and by reading what the baseline retriever returned. A correct page that neither found would be scored as a miss.
