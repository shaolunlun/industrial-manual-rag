"""Scoring of deviation flags (rag.deviation.score)."""

from rag.deviation import score


def flag(type_, *steps):
    return {"type": type_, "steps": list(steps)}


def test_exact_match():
    s = score([([flag("merged", 2, 3)], [flag("merged", 2, 3)])])
    assert s["merged"] == {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0}


def test_merged_needs_the_same_steps():
    s = score([([flag("merged", 2, 3, 4)], [flag("merged", 2, 3)])])["merged"]
    assert (s["tp"], s["fp"], s["fn"]) == (0, 1, 1)


def test_skips_count_one_step_at_a_time():
    s = score([([flag("skipped", 2, 5)], [flag("skipped", 2), flag("skipped", 5)])])["skipped"]
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 0)


def test_either_half_of_a_swap_counts_once():
    expected = [flag("reordered", 3, 4)]
    assert score([([flag("reordered", 4)], expected)])["reordered"]["tp"] == 1
    both = score([([flag("reordered", 3), flag("reordered", 4)], expected)])["reordered"]
    assert (both["tp"], both["fp"]) == (1, 0)


def test_flags_about_the_wrong_procedure_are_false():
    found = expected = [flag("skipped", 2)]
    s = score([(found, expected, False)])["all"]
    assert (s["tp"], s["fp"], s["fn"]) == (0, 1, 1)
    assert score([(found, expected, True)])["all"]["tp"] == 1


def test_no_flags_and_nothing_expected():
    s = score([([], [])])["all"]
    assert s["precision"] is None and s["recall"] is None
