"""Check that .env loads and the expected keys are present -- WITHOUT printing any secret.

Usage: uv run python scripts/check_env.py

Only reports: is the variable set, its length, whether its prefix looks right,
and whether the .env file has formatting problems (duplicate keys, a key glued
onto the end of the previous line). The value itself is never printed or logged.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"

# name -> expected prefix (None = no check)
EXPECTED = {"GROQ_API_KEY": "gsk_"}


def main() -> int:
    if not ENV_PATH.exists():
        print(f"[FAIL] {ENV_PATH.name} not found")
        return 1

    raw = ENV_PATH.read_text(encoding="utf-8-sig")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    keys = [ln.split("=", 1)[0].strip() for ln in lines if "=" in ln]

    problems: list[str] = []
    for k in set(keys):
        if keys.count(k) > 1:
            problems.append(f"{k} is defined {keys.count(k)} times (only one will be used)")
    for ln in lines:
        # e.g. FOO=barGROQ_API_KEY=gsk_...  -> two assignments glued together
        if len(re.findall(r"[A-Z][A-Z0-9_]*=", ln)) > 1:
            problems.append(f"line starting with {ln.split('=', 1)[0]!r} contains more than one KEY= assignment")

    load_dotenv(ENV_PATH, override=False)
    values = dotenv_values(ENV_PATH)

    ok = True
    for name, prefix in EXPECTED.items():
        val = os.getenv(name) or values.get(name)
        if not val:
            print(f"[FAIL] {name}: not set")
            ok = False
            continue
        has_ws = any(c.isspace() for c in val)
        prefix_ok = prefix is None or val.startswith(prefix)
        print(
            f"[{'OK' if prefix_ok and not has_ws else 'WARN'}] {name}: set, length={len(val)}, "
            f"prefix_ok={prefix_ok}, contains_whitespace={has_ws}"
        )
        ok &= prefix_ok and not has_ws

    for p in problems:
        print(f"[WARN] {p}")
    print(f"keys in .env: {sorted(set(keys))}")
    return 0 if ok and not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
