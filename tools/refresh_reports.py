"""Refresh presentation files from saved assessments without rerunning evaluation.

Run from the repository root with .venv/Scripts/python tools/refresh_reports.py.
"""

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pda.adapter import load_dataset
from pda.pipeline import load_config
from pda.report_layout import STYLE
from pda.review import render_report


def report_path(source):
    if source.name == "PLN-WTR-001.scorecard.json":
        return source.with_name("PLN-WTR-001.report.html")
    if source.name == "PLN-WTR-001.scorecard.DEMO-reviewed.json":
        return source.with_name("PLN-WTR-001.DEMO-reviewed.report.html")
    return source.with_suffix(".html")


def refresh():
    cfg, base = load_config(str(ROOT / "config" / "default.toml"))
    dataset = load_dataset(cfg["dataset"], str(base / cfg["dataset"]["root"]))
    reports = []
    for source in sorted((ROOT / "results").rglob("*.json")):
        record = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or not {"criteria", "domain_scores", "verdict_proposed", "plan_version"}.issubset(record):
            continue
        if record.get("demo_fixture") or "DEMO-reviewed" in source.name:
            continue
        destination = report_path(source)
        destination.write_text(render_report(record, dataset.rubric), encoding="utf-8")
        reports.append((source, destination, record))
        print(destination.relative_to(ROOT))
    e = html.escape
    page = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Assessment reports | Plan Desk Assessment</title>',
            f'<style>{STYLE}</style></head><body><main class="wrap"><header class="masthead"><div><p class="eyebrow">Plan Desk Assessment</p><h1>Assessment reports</h1><p class="muted">Submitted assessment reports</p></div></header><section class="section" style="margin-top:28px"><p>Open a report to review the proposed verdict, evidence, required actions and review history. Scores below are taken from the saved assessment records.</p><div class="table-wrap"><table><thead><tr><th>Plan and version</th><th>Report</th><th>Score / 100</th><th>Proposed verdict</th></tr></thead><tbody>']
    # Lead with the main demonstration; retain historical held-back results as saved.
    reports.sort(key=lambda item: (0 if item[0].parent.name == "water_plan_demo" else 1, "DEMO-reviewed" in item[0].name, item[0].name))
    for source, destination, record in reports:
        demo = record.get("demo_fixture") or "DEMO-reviewed" in source.name
        category = "Demonstration review" if demo else ("Water-plan assessment" if source.parent.name == "water_plan_demo" else "Held-back evaluation" if source.parent.name == "held_back_check" else "Plan assessment")
        page.append(f'<tr><td><strong>{e(record["plan_id"])}</strong><br><span class="caption">Version {e(record["plan_version"])}</span></td><td><a href="{e(destination.relative_to(ROOT / "results").as_posix())}">{category}</a></td><td><strong>{e(str(record["total"]))}</strong></td><td>{e(record["verdict_proposed"])}</td></tr>')
    page.append('</tbody></table></div></section><p><a href="../TECHNICAL_SUMMARY.pdf">Read the one-page technical summary</a></p><p class="caption">Reports are read-only. A human reviewer issues the final decision. The current release uses one model family; the challenge requires two.</p></main></body></html>')
    (ROOT / "results" / "index.html").write_text("\n".join(page), encoding="utf-8")
    print(f"Refreshed {len(reports)} reports and results/index.html")


if __name__ == "__main__":
    refresh()
