#!/usr/bin/env python3
"""Browser smoke test: open the live ConduitSurvey workbench, select the signed
card from Saved readings, and screenshot it. Reports console/page errors."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8266"
CARD_ID = "ccf7df4c5eaa4572a115ff263bf0cac1"
OUT = Path("/home/node/gsb203/ui-card.png")

errors = []
console_errors = []

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1100})
    page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    page.goto(BASE + "/", wait_until="networkidle", timeout=60000)
    page.wait_for_selector("h1", timeout=30000)
    h1 = page.inner_text("h1")
    print("H1:", h1)

    page.click('button[data-page="saved"]')
    page.wait_for_selector(f'button[data-reading="{CARD_ID}"]', timeout=30000)
    # the card is the newest reading -> first button in the list
    page.click(f'button[data-reading="{CARD_ID}"]')
    page.wait_for_selector("h2", timeout=30000)
    page.wait_for_timeout(1500)
    title = page.inner_text(".card-title h2")
    print("Opened reading:", title)
    body_text = page.inner_text("#app")
    for needle in ("CS-RES-CARD-20314-01", "10-85", "3.1", "confirmed",
                   "72,63", "needs-revisit", "2.7993"):
        print(f"contains {needle!r}:", needle in body_text)
    page.screenshot(path=str(OUT), full_page=True)
    print("screenshot:", OUT, OUT.stat().st_size, "bytes")

    # Open the masked trace reading to confirm its decision note renders.
    masked = "7ae3d17652f04ebdbb1d867eedc91365"
    page.click(f'button[data-reading="{masked}"]')
    page.wait_for_timeout(1200)
    mt = page.inner_text("#app")
    print("masked reading shows needs-revisit note:", "needs-revisit" in mt and "72,63" in mt)
    page.screenshot(path="/home/node/gsb203/ui-masked-trace.png", full_page=True)

    browser.close()

print("page errors:", errors)
print("console errors:", console_errors[:10])
sys.exit(1 if errors else 0)
