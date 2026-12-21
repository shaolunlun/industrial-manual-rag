"""The committed results must be reproducible from the saved runs, and the paired test must be right.

These read only committed files (experiments/, data/eval/), so they pass on a fresh clone without
the PDFs, the index or Ollama.
"""

import pytest

from rag.compare import TABLE, mcnemar, table_text


def test_table_md_is_rebuilt_exactly_from_the_saved_runs():
    # If this fails, a summary.json changed or table.md was edited by hand:
    # run `uv run python -m rag.compare table` and look at the diff before committing.
    assert table_text() == TABLE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("only_a", "only_b", "p"),
    [
        (3, 0, 0.25),          # 2 * (1/2)^3
        (16, 0, 2 / 2**16),    # agent vs one prompt on the deviation test: 3.1e-5
        (1, 1, 1.0),           # a tie can't be evidence either way: capped at 1
        (10, 3, 0.0923),       # dense-small-512-k5 vs baseline on dev: p = 0.09
        (4, 6, 0.7539),        # the same two on test: p = 0.75
    ],
)
def test_exact_mcnemar(only_a, only_b, p):
    both = 5  # questions both get right or both get wrong don't change the test
    a = [True] * only_a + [False] * only_b + [True] * both + [False] * both
    b = [False] * only_a + [True] * only_b + [True] * both + [False] * both
    won, lost, got = mcnemar(a, b)
    assert (won, lost) == (only_a, only_b)
    assert got == pytest.approx(p, abs=1e-4)
