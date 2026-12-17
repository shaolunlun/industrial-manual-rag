"""The LLM judge: small yes/no questions with a fixed rubric, never "rate this answer from 1 to 5".

Three checks, each about one thing:
  support      does this source text support this one claim from the answer?
  key_point    does the answer state this one fact that a complete answer needs?
  consistency  does the answer contradict the reference answer?

Small questions are easier for an 8B model, and a person can check a verdict in seconds. The judge
has to show its evidence before its verdict. For support that is a quote, and code checks that the
quote really is in the source: the first version of this judge sometimes "quoted" the claim itself.
Code also checks the numbers in a claim, because the judge overlooks changed ones.
The support check doesn't see the question, because the judge then checked whether the source
answers the question instead of whether it supports the claim.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from rag.ingest import ROOT
from rag.llm import LLM

CACHE = ROOT / "data" / "cache" / "judge"

SUPPORT = """You check whether a source text supports a claim made by an assistant.

supported: the source states every part of the claim, or it follows directly from it. Different wording is fine.
not_supported: the source says something else, or any part of the claim (a number, name, condition, action, or an order such as "first") is not in the source.

Judge only against the source text. Don't use your own knowledge, even if the claim is true.
A full line, if given, only shows the sentence that the claim is part of. It is not evidence.

Steps:
1. quote: copy the words from SOURCE TEXT that come closest to the claim, exactly as written there. Write "none" if there are no such words.
2. reason: compare the claim with the source in one or two sentences.
3. verdict."""

KEY_POINT = """You check whether an answer contains one required fact.

present: the answer states this fact. Different wording is fine, and so is extra detail.
missing: the answer doesn't state it, states only part of it, or says something different.

Judge only what the answer says, not whether it is true. First give a short reason, then the verdict."""

CONSISTENCY = """You compare an answer with a reference answer that is known to be correct.

contradicts: one statement in the answer and one statement in the reference cannot both be true: a different number, value, unit, name or condition for the same thing, the opposite instruction, or the same steps in a different order.
consistent: there is no such pair. An answer that leaves something out is consistent. An answer that adds steps, advice or details that the reference doesn't mention is consistent too.

These are safety manuals, so a wrong value can hurt someone. Never excuse a different value as a typing error or a small difference.

Steps:
1. answer_says: the statement in the answer that conflicts with the reference, or "none".
2. reference_says: the statement in the reference it conflicts with, or "none". If the reference says nothing about it, there is no conflict: write "none".
3. verdict: contradicts only if you named both statements and they cannot both be true."""

RUBRICS = {  # check: (system prompt, what to write before the verdict, good verdict, bad verdict)
    "support": (SUPPORT, ("quote", "reason"), "supported", "not_supported"),
    "key_point": (KEY_POINT, ("reason",), "present", "missing"),
    "consistency": (CONSISTENCY, ("answer_says", "reference_says"), "consistent", "contradicts"),
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def quote_found(quote: str, source: str, need: float = 0.8) -> bool:
    """Are at least 80% of the quote's three-word sequences in the source?

    Not an exact match: the model drops table bars and joins lines when it copies.
    """
    q, s = _words(quote), _words(source)
    if len(q) < 3:
        return bool(q) and " ".join(q) in " ".join(s)
    in_source = set(zip(s, s[1:], s[2:]))
    grams = list(zip(q, q[1:], q[2:]))
    return sum(g in in_source for g in grams) / len(grams) >= need


_NUMBER_WORDS = dict(
    zip("one two three four five six seven eight nine ten".split(), map(str, range(1, 11)))
)


def missing_numbers(claim: str, source: str) -> list[str]:
    """Numbers in the claim that the source doesn't contain, in digits or as a word.

    The judge accepted 5 of 13 claims with a changed number in our tests, so code checks this.
    """

    def numbers(text: str) -> list[str]:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())  # 80,000 = 80000
        digits = [n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", text)]
        return digits + [_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text) if w in _NUMBER_WORDS]

    known = set(numbers(source))
    in_digits = re.sub(r"[A-Za-z]+", " ", claim)  # number words in a claim ("one of the") are too vague
    return [n for n in numbers(in_digits) if n not in known]


def _ask(llm: LLM, system: str, user: str, schema: dict) -> str:
    """Same question, same verdict: saved on disk, so a run can be repeated without the model."""
    key = json.dumps([llm.config.model, system, user, schema], ensure_ascii=False)
    path = CACHE / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = llm.chat(system, user, max_tokens=500, schema=schema).text
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def judge(llm: LLM, check: str, question_asked: str = "", **parts: str) -> tuple[bool, str]:
    """Return (verdict is the good one, reason). `parts` are shown to the judge in the given order.

    `question_asked` isn't shown: a claim may repeat a number from it ("at 100 mA ...").
    """
    system, fields, good, bad = RUBRICS[check]
    schema = {
        "type": "object",
        "properties": {f: {"type": "string"} for f in fields} | {"verdict": {"enum": [good, bad]}},
        "required": [*fields, "verdict"],
        "additionalProperties": False,
    }
    user = "\n\n".join(f"{name.upper().replace('_', ' ')}:\n{text}" for name, text in parts.items())
    result = json.loads(_ask(llm, system, user, schema))
    ok = result["verdict"] == good
    if check == "consistency":
        if result["reference_says"].strip().lower().rstrip(".") in ("", "none"):
            ok = True  # the rubric asks for two statements: without one, nothing is contradicted
        return ok, f"answer: {result['answer_says']} | reference: {result['reference_says']}"
    if check == "support" and ok and not quote_found(result["quote"], parts["source_text"]):
        return False, "the judge said supported, but its quote is not in the source"
    if check == "support" and ok and (wrong := missing_numbers(parts["claim"], parts["source_text"] + " " + question_asked)):
        return False, f"the judge said supported, but the source doesn't contain {', '.join(wrong)}"
    return ok, result["reason"]


# ---------------------------------------------------------------- answer -> claims


@dataclass
class Claim:
    text: str  # without citation marks
    cited: list[int]  # source numbers; empty = the model gave no citation for it
    line: str  # the whole line if the claim is only a piece of it, else ""


_CITED = re.compile(r"(?:\s*\[\d+\])+")
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")
# "The sources do not cover X" is about the sources, not about the machine: nothing to support it.
_COVERAGE_NOTE = re.compile(r"\bsources?\b.*\b(?:do|does|did)(?: not|n't)\b", re.I)


def split_claims(text: str) -> list[Claim]:
    """Cut an answer after each citation: the model cites at the end of what the source covers,
    which can be several sentences or part of one. Text after a line's last citation is a claim
    without citation. Headings and notes on what the sources don't cover are left out.
    """
    claims = []
    for raw in text.splitlines():
        line = _LIST_MARK.sub("", raw.replace("**", "")).strip()
        whole, start = _CITED.sub("", line), 0
        marks = [(m.start(), m.end()) for m in _CITED.finditer(line)]
        for mark_start, mark_end in [*marks, (len(line), len(line))]:
            segment = line[start:mark_start].lstrip(" .,;:")
            cited = [int(n) for n in re.findall(r"\d+", line[mark_start:mark_end])]
            start = mark_end
            sentences = [x for x in _SENTENCE.split(segment) if not _COVERAGE_NOTE.search(x)]
            claim = " ".join(sentences).strip()
            if re.search(r"\w", claim) and not (claim.endswith(":") and not cited):
                # Only a real fragment needs its line: shown next to a complete claim, the judge
                # "quoted" the line instead of the source. A missing full stop isn't a fragment.
                complete = claim[0].isupper() or claim.strip(" .") == whole.strip(" .")
                claims.append(Claim(claim, list(dict.fromkeys(cited)), "" if complete else whole))
    return claims
