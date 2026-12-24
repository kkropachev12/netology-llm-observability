#!/Library/Frameworks/Python.framework/Versions/3.10/bin/python3.10
"""Capture actual Langfuse UI screens after a completed live experiment run."""

import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.config import get_langfuse_host, load_env  # noqa: E402
from src.langfuse_export import credential_values  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUTPUT = PROJECT / "artifacts" / "screenshots"
TIMEOUT = 60_000
ROWS = "tbody tr, [role=rowgroup] [role=row]"


def screenshot(page, name):
    secret_values = list(credential_values())
    email = os.environ.get("LANGFUSE_UI_EMAIL", "")
    if "@" in email:
        secret_values.append(email.split("@", 1)[0])
    page.evaluate(r"""secrets => {
        const nodes = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        const pattern = /[\w.+%-]+@[\w.-]+\.[a-z]{2,}|\b(?:sk-|pk-lf-|or-v1-)[\w-]+/i;
        const sensitive = text => pattern.test(text) || secrets.some(s => s &&
            (s.length >= 6 ? text.toLowerCase().includes(s.toLowerCase()) : text.trim() === s));
        while (nodes.nextNode()) {
            const node = nodes.currentNode;
            if (sensitive(node.textContent)) {
                const target = node.parentElement?.closest('button, [role=button], [role=menuitem]') || node.parentElement;
                target?.setAttribute('data-screenshot-redact', '');
            }
        }
        for (const element of document.querySelectorAll('[title], [aria-label], input')) {
            if (sensitive([element.title, element.getAttribute('aria-label'), element.value].filter(Boolean).join(' '))) {
                element.setAttribute('data-screenshot-redact', '');
            }
        }
        for (const element of document.querySelectorAll('[data-slot="avatar"], [data-slot="avatar-fallback"], [class*="avatar"], [data-testid*="user-menu"], [aria-label*="account" i], [aria-label*="profile" i]')) {
            element.setAttribute('data-screenshot-redact', '');
        }
    }""", secret_values)
    page.screenshot(path=OUTPUT / name, mask=[page.locator('[data-screenshot-redact]')],
                    mask_color="#222222", animations="disabled")
    print(f"Captured {name}", flush=True)


def wait_for_table(page):
    page.locator(ROWS).first.wait_for(state="visible", timeout=TIMEOUT)
    page.wait_for_function("""selector => [...document.querySelectorAll(selector)].some(row =>
        row.innerText.trim().length > 0 && !row.querySelector('.animate-pulse'))""", arg=ROWS)


def wait_for_row(page, text):
    row = page.locator(ROWS).filter(has_text=text).first
    row.wait_for(state="visible", timeout=TIMEOUT)
    page.wait_for_function("""({selector, text}) => [...document.querySelectorAll(selector)].some(row =>
        row.innerText.includes(text) && !row.querySelector('.animate-pulse'))""",
        arg={"selector": ROWS, "text": text})
    return row


def project_url(page, host):
    snapshots = PROJECT / "artifacts" / "langfuse_snapshots" / "datasets.json"
    if snapshots.is_file():
        for dataset in json.loads(snapshots.read_text(encoding="utf-8"))["data"]:
            if dataset["name"] == "saas-support-triage-eval-v2" and dataset.get("projectId"):
                return f"{host}/project/{dataset['projectId']}"
    # The completed SDK run identifies the same project as the public API keys.
    results_path = PROJECT / "artifacts" / "experiment_results.json"
    if results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        if results.get("langfuse_readback"):
            for run in results["task5"]["models"].values():
                url = run.get("experiment_url") or ""
                match = re.search(r"/project/([^/?#]+)", urlsplit(url).path)
                if match and urlsplit(url).netloc == urlsplit(host).netloc:
                    return f"{host}/project/{match[1]}"
    for _ in range(3):
        match = re.search(r"/project/([^/?#]+)", urlsplit(page.url).path)
        if match:
            return f"{host}/project/{match[1]}"
        project_link = page.locator('a[href^="/project/"]').first
        organization = page.locator('a[href^="/organization/"]').first
        project_link.or_(organization).first.wait_for(state="visible", timeout=TIMEOUT)
        if project_link.is_visible():
            href = project_link.get_attribute("href")
            match = re.search(r"/project/([^/?#]+)", href or "")
            if match:
                return f"{host}/project/{match[1]}"
        organization.click()
        page.wait_for_load_state("networkidle", timeout=TIMEOUT)
    raise RuntimeError("Project link could not be discovered")


def capture(page, base):
    results = json.loads((PROJECT / "artifacts" / "experiment_results.json").read_text(encoding="utf-8"))
    page.goto(f"{base}/traces", wait_until="domcontentloaded")
    search = page.get_by_placeholder("Search...").first
    search.fill("task1-basic-tracing")
    search.press("Enter")
    trace_row = wait_for_row(page, "task1-basic-tracing")
    screenshot(page, "01_traces_table.png")

    table_url = page.url
    trace_link = trace_row.locator(
        'a[href*="traceId="], a[href*="/trace/"], a[href*="peek="]'
    ).first
    if trace_link.count():
        trace_link.click()
    else:
        trace_row.click()
    page.wait_for_function(
        """url => location.href !== url || !!document.querySelector('[role="dialog"][data-state="open"]')""",
        arg=table_url, timeout=TIMEOUT)
    page.get_by_text("openai-chat-completion", exact=False).first.wait_for(
        state="visible", timeout=TIMEOUT)
    page.locator('button[title*="Timeline" i], button[aria-label*="Timeline" i]').first.click()
    page.get_by_text("openai-chat-completion", exact=False).first.wait_for(
        state="visible", timeout=TIMEOUT)
    screenshot(page, "02_trace_detail_waterfall.png")

    page.goto(f"{base}/prompts", wait_until="domcontentloaded")
    page.get_by_text("lesson-3608721-v2", exact=True).first.click()
    page.get_by_text("support", exact=True).first.click()
    page.get_by_text(re.compile(r"Version|Versions", re.I)).first.wait_for(state="visible", timeout=TIMEOUT)
    page.get_by_text("Ты специалист службы поддержки", exact=False).first.wait_for(state="visible", timeout=TIMEOUT)
    screenshot(page, "03_prompts_versions.png")

    dataset_snapshot = json.loads((PROJECT / "artifacts/langfuse_snapshots/datasets.json").read_text(encoding="utf-8"))
    dataset = next(d for d in dataset_snapshot["data"] if d["name"] == results["task5"]["dataset_name"])
    runs_url = f"{base}/datasets/{dataset['id']}/experiments"
    for attempt in range(2):
        try:
            page.goto(runs_url, wait_until="domcontentloaded")
            for run in results["task5"]["models"].values():
                page.locator(ROWS).filter(has_text=run["run_name"]).first.wait_for(state="visible", timeout=TIMEOUT)
                page.wait_for_function("""({selector, name, score}) => [...document.querySelectorAll(selector)].some(row =>
                    row.innerText.includes(name) && [...row.querySelectorAll('td')].some(cell => cell.innerText.trim() === '8')
                    && row.innerText.includes(score))""", arg={"selector": ROWS, "name": run["run_name"],
                    "score": f"{run['aggregate_metrics']['mean_format_and_constraints']:.4f}"}, timeout=120_000)
            break
        except PlaywrightTimeoutError:
            if attempt:
                raise
            print("Retrying dataset runs UI while metrics load", flush=True)
    screenshot(page, "04_datasets_runs.png")

    page.goto(f"{base}/scores", wait_until="domcontentloaded")
    wait_for_table(page)
    names = ("user_rating", "llm_judge", "format_and_constraints", "implicit_user_satisfaction", "pass_rate")
    while True:
        rows = page.locator(ROWS).filter(has_text=re.compile("|".join(names)))
        if rows.count() and rows.first.is_visible():
            # Keep both score names and numerical values inside the screenshot viewport.
            value_header = page.get_by_role("columnheader", name="Value", exact=True)
            value_header.first.scroll_into_view_if_needed()
            screenshot(page, "05_scores.png")
            break
        button = page.get_by_role("button", name=re.compile(r"next page", re.I)).first
        if not button.count() or button.is_disabled():
            raise RuntimeError("Experiment scores were not found in the UI")
        before = page.locator("tbody").inner_text()
        button.click()
        page.wait_for_function('(old) => document.querySelector("tbody")?.innerText !== old', arg=before)
        wait_for_table(page)


def main():
    load_env()
    host = get_langfuse_host()
    email = os.environ.get("LANGFUSE_UI_EMAIL")
    password = os.environ.get("LANGFUSE_UI_PASSWORD")
    if not email or not password:
        raise SystemExit("Missing LANGFUSE_UI_EMAIL or LANGFUSE_UI_PASSWORD")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=CHROME, headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.set_default_timeout(TIMEOUT)
            page.goto(f"{host}/auth/sign-in", wait_until="domcontentloaded")
            page.locator('input[type="email"], input[name="email"]').first.fill(email)
            page.locator('input[type="password"]').first.fill(password)
            page.locator('button[type="submit"]').first.click()
            page.wait_for_url(lambda url: "/auth/sign-in" not in url, timeout=TIMEOUT)
            page.wait_for_load_state("networkidle", timeout=TIMEOUT)
            capture(page, project_url(page, host))
        except Exception as exc:
            # Playwright exceptions can include form values or page content.
            raise SystemExit(f"UI capture failed: {type(exc).__name__}") from None
        finally:
            browser.close()
    print("Saved five Langfuse UI screenshots")


if __name__ == "__main__":
    main()
