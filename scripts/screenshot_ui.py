"""Screenshots of the demo UI for the README: one question, one procedure check.

The API, the UI and Ollama must be running (`docker compose up`, or the two `uv run` commands in the
README). Playwright drives the Edge that Windows already has, so no browser is downloaded; it isn't
a project dependency, uv fetches it for this run only:

    uv run --with playwright python scripts/screenshot_ui.py [--url http://localhost:8501]

Both examples use the OSHA lockout booklet (public domain): no AutomationDirect text in the images.
The answers are whatever the model gives on the day; look at the images before committing them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
QUESTION = "What must be done before removing a lockout device to test a machine?"
# Lockout before service, with step 5 (release stored energy) left out and step 3 (isolate) done
# after the lock went on.
ACTIONS = [
    "Told the operators the press was going down",
    "Switched the press off",
    "Put my lock and tag on the disconnect switch",
    "Opened the disconnect switch",
    "Pressed start: nothing moved",
]
WIDTH = 1000
WAIT_MS = 300_000  # the first call after Ollama starts can take minutes


def capture(page: Page, name: str) -> None:
    """Grow the window to the content's height (Streamlit scrolls inside its own container, so a
    full-page screenshot alone would stop at the window), then save."""
    page.mouse.move(0, 0)  # no hover colour on the button just clicked
    page.set_viewport_size({"width": WIDTH, "height": 600})  # the last page's height would stay
    page.wait_for_timeout(1000)
    height = page.evaluate(
        "Math.max(...[...document.querySelectorAll('*')].map(e => e.scrollHeight))"
    )
    page.set_viewport_size({"width": WIDTH, "height": min(height, 4000)})
    page.wait_for_timeout(500)
    page.screenshot(path=OUT / f"{name}.png")


def ask(page: Page, url: str) -> None:
    page.goto(url)
    page.get_by_label("Question").fill(QUESTION)
    page.get_by_role("button", name="Ask").click()
    page.get_by_text("Sources", exact=True).wait_for(timeout=WAIT_MS)
    page.locator("summary").filter(has_text="Control of Hazardous Energy").first.click()
    capture(page, "ask")


def check(page: Page, url: str) -> None:
    page.goto(f"{url}/check")
    page.get_by_label("What the technician did, one action per line").fill("\n".join(ACTIONS))
    page.get_by_role("button", name="Check").click()
    page.get_by_text("Compared with:").wait_for(timeout=WAIT_MS)
    capture(page, "check")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    url = ap.parse_args().url.rstrip("/")
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(
            viewport={"width": WIDTH, "height": 900}, device_scale_factor=1.5, color_scheme="light"
        )
        ask(page, url)
        check(page, url)
        browser.close()
    print(f"saved {OUT / 'ask.png'} and {OUT / 'check.png'}")


if __name__ == "__main__":
    main()
