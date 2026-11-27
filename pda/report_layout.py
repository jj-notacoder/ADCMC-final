"""Accessible, self-contained presentation of assessment facts.

This module formats existing results. It never scores a plan, edits evidence,
or changes the review record. Source quotations remain verbatim.
"""

import html
import re
from datetime import datetime


STYLE = """
:root{color-scheme:light;--ink:#192c3a;--muted:#50616d;--line:#d9e2e8;--paper:#fff;--bg:#f3f6f8;--navy:#172f40;--teal:#14665f;--soft:#eaf4f2;--amber:#81520e;--amber-bg:#fff5df;--red:#a12e35;--red-bg:#fff0f0}
*{box-sizing:border-box}html{scroll-padding-top:24px}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 'Segoe UI',Arial,Tahoma,sans-serif}a{color:var(--teal);text-underline-offset:3px}a:focus-visible{outline:3px solid #be7b13;outline-offset:5px}p{margin:0 0 14px}h1,h2,h3,h4{line-height:1.3;margin:0;color:var(--ink)}h1{font-size:34px;letter-spacing:-.7px;font-weight:650}h2{font-size:24px;font-weight:650}h3{font-size:19px}h4{font-size:16px}.ar,[lang=ar]{font-family:Tahoma,'Segoe UI',Arial,sans-serif;letter-spacing:normal;line-height:1.85}.ar{display:block;font-weight:400;font-size:.91em;margin-top:5px}.muted,.caption{color:var(--muted)}.caption{font-size:13px}.mono{font-family:Consolas,'Courier New',monospace;font-size:12px;overflow-wrap:anywhere}strong{font-weight:650}.wrap{max-width:1180px;margin:auto;padding:40px 36px 64px}.masthead{display:flex;justify-content:space-between;gap:24px;align-items:start;border-bottom:2px solid var(--navy);padding-bottom:27px}.eyebrow{text-transform:uppercase;font-size:12px;font-weight:700;letter-spacing:1.6px;color:var(--teal);margin:0 0 8px}.masthead .ar{font-size:20px;text-align:left;color:var(--muted)}.identity{text-align:right;flex-shrink:0;font-size:14px}.identity strong{font-size:19px;display:block}.metadata{display:flex;flex-wrap:wrap;gap:12px 32px;font-size:13px;color:var(--muted);padding:17px 0}.metadata b{color:var(--ink);font-weight:600}.notice{padding:16px 20px;border:1px solid #e4cc97;background:var(--amber-bg);border-radius:8px;margin:12px 0 20px;color:#67430f}.notice p:last-child{margin:0}.notice .ar{font-size:14px}.demo-notice{background:#eef0fa;border-color:#cbd1e7;color:#303e70}.nav{display:flex;gap:4px 8px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding:0 0 18px;margin:0 0 30px}.nav a{font-size:14px;font-weight:600;padding:9px 12px;text-decoration:none;border-radius:5px}.nav a:hover{background:#e2edea}.section{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:30px;margin:0 0 24px}.section-heading{display:flex;gap:16px;align-items:start;padding-bottom:20px;margin-bottom:22px;border-bottom:1px solid var(--line)}.section-number{font-size:13px;font-weight:700;letter-spacing:1px;color:var(--teal);padding-top:7px}.section-heading .ar{font-size:16px;color:var(--muted)}.lead{color:var(--muted);max-width:80ch}.summary-grid{display:grid;grid-template-columns:1.05fr 1fr 1fr;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:24px}.summary-cell{padding:23px;border-right:1px solid var(--line)}.summary-cell:last-child{border:0}.summary-score{background:var(--navy);color:white}.summary-score .label,.summary-score .ar{color:#dbe6ec}.label{font-size:13px;font-weight:600;color:var(--muted);display:block}.score-big{white-space:nowrap;font-size:52px;line-height:1.2;font-weight:650;letter-spacing:-1.5px;margin:8px 0}.score-big small{font-size:17px;font-weight:400;letter-spacing:0;color:#dbe6ec}.verdict{font-size:27px;font-weight:650;margin:12px 0 0;line-height:1.3}.verdict .ar{font-size:18px}.conditional{color:var(--amber)}.pass{color:var(--teal)}.refused{color:var(--red)}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}.metric{padding:4px 18px 4px 0;border-right:1px solid var(--line)}.metric:last-child{border:0}.metric strong{font-size:26px;line-height:1.2;display:block;margin-bottom:5px}.metric .ar{font-size:12px;color:var(--muted)}.bilingual{display:grid;grid-template-columns:1fr 1fr;gap:28px}.bilingual>div{min-width:0}.bilingual p[lang=ar]{font-size:15px;line-height:1.9}.rule{border-top:1px solid var(--line);padding-top:18px;margin-top:8px}.rule .ar{font-size:14px;color:var(--muted)}.finding{padding:22px 0;border-bottom:1px solid var(--line);break-inside:avoid}.finding:first-of-type{padding-top:0}.finding:last-child{border-bottom:0;padding-bottom:0}.finding h3{margin-bottom:9px}.finding .ar{font-size:14px;color:var(--muted)}.badge{display:inline-block;padding:3px 9px;border-radius:4px;font-size:12px;font-weight:650;line-height:1.5;background:var(--soft);color:var(--teal)}.badge.attention{background:var(--amber-bg);color:var(--amber)}.badge.critical{background:var(--red-bg);color:var(--red)}.comparison{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:15px 0}.comparison>div{padding:15px 18px;border:1px solid var(--line);border-radius:6px;background:#f8fafb}.comparison strong{font-size:26px;display:block;margin-top:3px;font-variant-numeric:tabular-nums}.comparison small{font-size:14px}.empty{padding:12px 16px;background:#f6f9f8;border-left:3px solid #81aea4;color:var(--muted)}.empty .ar{font-size:14px}.actions{list-style:none;margin:0;padding:0;counter-reset:actions}.actions>li{counter-increment:actions;border-bottom:1px solid var(--line);padding:21px 0 21px 46px;position:relative;break-inside:avoid}.actions>li:first-child{padding-top:0}.actions>li:before{content:counter(actions,decimal-leading-zero);position:absolute;left:0;color:var(--teal);font-size:14px;font-weight:700}.actions>li:last-child{border:0;padding-bottom:0}.actions .ar{font-size:14px;color:var(--muted)}.assignments{display:flex;flex-wrap:wrap;gap:6px 28px;font-size:13px;color:var(--muted);margin-top:12px}.assignments b{color:var(--ink)}.assignments span{min-width:0}.table-wrap{width:100%}table{border-collapse:collapse;width:100%;font-size:14px;table-layout:fixed}th{text-align:left;background:#eff4f6;font-size:12px;text-transform:uppercase;letter-spacing:.5px;font-weight:650}th,td{padding:14px 12px;border-bottom:1px solid var(--line);vertical-align:middle;overflow-wrap:anywhere}tbody tr:last-child td{border-bottom:0}tbody tr:nth-child(even){background:#fafcfd}.domain-name{width:50%}.domain-name .ar{font-size:13px;color:var(--muted)}.domain-score{width:13%;font-size:18px;font-weight:650;font-variant-numeric:tabular-nums}.domain-state{width:22%}.domain-id{width:8%;color:var(--muted)}.bar{display:block;height:4px;background:#e3e9ec;border-radius:3px;margin-top:9px;overflow:hidden}.bar span{display:block;height:4px;background:var(--teal)}.bar .low{background:#b77b22}.legend{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 22px}.legend span{font-size:12px;border:1px solid var(--line);padding:6px 10px;border-radius:4px}.domain-group{margin:28px 0 18px;padding:14px 0;border-bottom:2px solid var(--navy);break-after:avoid}.domain-group .ar{font-size:15px;color:var(--muted)}.criterion{border:1px solid var(--line);border-radius:8px;margin-bottom:18px;break-inside:avoid}.criterion-head{display:flex;justify-content:space-between;align-items:start;gap:20px;padding:19px 22px;background:#f7fafb;border-radius:8px 8px 0 0}.criterion-title{min-width:0}.criterion-id{font-size:12px;font-weight:700;color:var(--teal);display:block;margin-bottom:5px}.criterion-title h4{font-size:17px;line-height:1.5}.criterion-title .ar{font-size:14px;color:var(--muted)}.mark{white-space:nowrap;text-align:center;min-width:70px;line-height:1.1}.mark strong{font-size:28px}.mark small{font-size:14px;color:var(--muted)}.mark-label{font-size:11px;display:block;margin-top:8px;color:var(--muted)}.criterion-body{padding:20px 22px}.criterion-body p{font-size:14px;margin-bottom:12px}.anchor{font-size:13px;color:var(--muted);padding-bottom:14px;border-bottom:1px solid var(--line);margin-bottom:16px}.anchor .ar{font-size:13px}.quote{margin:10px 0 15px;padding:14px 18px;background:#f3f7f7;border-left:3px solid #61948a;font-size:15px;line-height:1.75;overflow-wrap:anywhere}.evidence-meta{font-size:12px;color:var(--muted);margin-bottom:6px}.reason{font-size:14px;line-height:1.75}.criterion-notes{margin:12px 0 0;padding:12px 16px 12px 30px;background:var(--amber-bg);font-size:13px;border-radius:5px}.criterion-notes li+li{margin-top:6px}.plain-list{padding-left:22px;margin:0}.plain-list li{padding:5px 0;overflow-wrap:anywhere}.plain-list .ar{font-size:14px;color:var(--muted)}.facts{display:grid;grid-template-columns:180px 1fr;gap:12px 24px;font-size:14px;margin:0}.facts dt{color:var(--muted)}.facts dd{margin:0;min-width:0;overflow-wrap:anywhere}.method-note{margin-top:22px;padding-top:18px;border-top:1px solid var(--line);font-size:14px}.audit{padding:18px 0;border-bottom:1px solid var(--line)}.audit:last-child{border:0;padding-bottom:0}.audit .caption{margin-top:6px}.signoff{padding:18px;background:var(--soft);border:1px solid #b7d2cc;border-radius:6px;margin-bottom:18px}.footer{font-size:12px;color:var(--muted);padding:0 4px}.footer p{margin-bottom:7px}.skip{position:absolute;left:-9999px}.skip:focus{left:20px;top:10px;background:#fff;padding:12px;z-index:2}
@media(max-width:760px){.wrap{padding:24px 16px 40px}h1{font-size:28px}.masthead{display:block}.identity{text-align:left;margin-top:18px}.section{padding:21px 18px}.summary-grid{grid-template-columns:1fr}.summary-cell{border:0;border-bottom:1px solid var(--line);padding:19px}.metrics{grid-template-columns:repeat(2,1fr);gap:20px}.metric:nth-child(2){border:0}.bilingual{grid-template-columns:1fr;gap:4px}.comparison{grid-template-columns:1fr 1fr}.comparison>div{padding:12px}.comparison strong{font-size:22px}.facts{grid-template-columns:1fr;gap:3px}.facts dd{margin-bottom:12px}.criterion-head{padding:16px;gap:12px}.criterion-body{padding:16px}.mark{min-width:52px}.nav{gap:2px}.nav a{padding:8px}.domain-name{width:47%}.domain-id{width:10%}.domain-score{width:18%}.domain-state{width:25%}td,th{padding:12px 6px}.domain-state .badge{padding:3px 5px;font-size:11px}.section-heading{gap:10px}h2{font-size:22px}}
@page{size:A4;margin:15mm 14mm;@bottom-left{content:"Plan Desk Assessment";font:8pt Arial;color:#50616d}@bottom-right{content:"Page " counter(page);font:8pt Arial;color:#50616d}} @media print{body{background:white;font-size:10pt;color:#17212b}.wrap{max-width:none;padding:0}.masthead{padding-bottom:14px}.nav,.skip{display:none}.section{border:0;border-radius:0;padding:0;margin:22px 0}.section-heading{padding-bottom:10px;margin-bottom:14px;break-after:avoid}.section-number{padding-top:4px}h1{font-size:24pt}h2{font-size:17pt}h3{font-size:13pt}.masthead .ar{font-size:14pt}.metadata{font-size:9pt;gap:8px 20px}.summary-grid{grid-template-columns:1fr 1fr 1fr;break-inside:avoid}.summary-score{background:#eef3f6;color:#192c3a}.summary-score .label,.summary-score .ar,.score-big small{color:#50616d}.score-big{font-size:34pt}.summary-cell{padding:15px}.verdict{font-size:19pt}.metrics{gap:12px;break-inside:avoid}.metric strong{font-size:18pt}.metric .label{font-size:9pt}.bilingual{gap:22px}.bilingual p[lang=ar]{font-size:10pt}.notice{font-size:10pt;padding:12px 14px}.notice .ar{font-size:9pt}.criterion{break-inside:avoid;margin-bottom:13px}.criterion-head{padding:12px 14px}.criterion-title h4{font-size:11pt}.criterion-title .ar{font-size:10pt}.criterion-body{padding:12px 14px}.criterion-body p,.reason{font-size:10pt}.quote{font-size:10pt;padding:10px 12px}.anchor,.anchor .ar{font-size:9pt}.domain-group{break-after:avoid;margin-top:22px}.plain-list li{padding:4px 0}a{color:inherit;text-decoration:none}.footer{font-size:8pt}th,td{padding:9px 7px}thead{display:table-header-group}tr{break-inside:avoid}.facts{font-size:9pt}.caption,.evidence-meta{font-size:8pt}.finding{padding:16px 0}.section-heading .ar{font-size:11pt}.plain-list li,.limits-block,.footer{break-inside:avoid}h3{break-after:avoid}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def _e(value):
    return html.escape(str(value))


def _number(value):
    if value is None:
        return "Not recorded"
    try:
        return f"{float(value):,.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(value)


def _plain(value):
    """Use conventional punctuation in explanatory text, never in source quotes."""
    text = str(value or "")
    for old, new in {"\u2014": " - ", "\u2013": "-", "\u2011": "-", "\u2264": "at most ", "\u2265": "at least ", "\u2192": " to ", "\u00b3": "3", "\u00a7": "Section ", "\u2026": "..."}.items():
        text = text.replace(old, new)
    return text


def _date(value):
    if not value:
        return "Not recorded"
    if value == "demo":
        return "Demonstration fixture"
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        zone = dt.strftime("%z")
        zone = f" UTC{zone[:3]}:{zone[3:]}" if zone else ""
        return dt.strftime("%d %b %Y, %H:%M") + zone
    except ValueError:
        return str(value)


FACETS = {
    "trigger_quant": "measurable activation triggers", "level": "activation levels",
    "position": "named responsible positions", "validated_ev": "validation from an exercise or event",
    "declare": "declaration authority", "declarer_position": "a named declaring position",
    "facility_id": "facility references", "score_check": "a check of current facility scores",
    "facility_plan": "facility plan references", "date": "dates", "need": "resource requirements",
    "available": "available quantities", "shortfall": "resource shortfalls", "quantity": "quantities",
    "records": "response records", "system": "the recording system", "retention": "record retention periods",
    "languages": "language requirements", "vulnerable": "vulnerable groups", "timing": "action timings",
    "standdown": "stand-down arrangements", "sequence": "the action sequence", "legal": "legal authority",
    "organisation": "responsible organisations", "standard": "applicable standards", "edition": "standard editions",
    "binds": "binding requirements", "delegate": "delegated powers", "area": "the geographical scope",
    "population": "the affected population", "time_frame": "the planning period", "assumption": "assumptions",
    "risk_ref": "risk register references", "phase": "response phases", "duration": "phase durations",
    "transition": "phase transitions", "rating": "risk severity", "tolerable": "risk tolerance",
    "knockon": "knock-on hazards", "activates": "activation arrangements", "channel": "communication channels",
    "recipients": "notification recipients", "national": "national escalation", "lead": "the lead entity",
    "alternate": "deputies", "commit": "resource commitment authority", "limit": "authority limits",
    "resource_ref": "inventory references", "closing_action": "actions to close gaps", "coordination": "coordination arrangements",
    "backup": "backup communications", "warning": "public warning arrangements", "media_lines": "media messages",
    "liaison": "liaison arrangements", "report_rhythm": "the reporting schedule", "lead_time": "advance action timings",
    "protracted": "a prolonged response", "decision_point": "decision points", "handoff": "handover arrangements",
    "continuity": "service continuity", "procurement": "procurement authority", "agreement_ref": "agreement references",
    "owner": "the plan owner", "keep_current": "responsibility for keeping the plan current", "expiry": "expiry dates",
    "review_trigger": "review triggers", "distribution": "the distribution list", "version": "version control",
    "authoritative": "the authoritative language version", "training": "training arrangements", "schedule": "an exercise schedule",
}


def _facet_list(values):
    return ", ".join(FACETS.get(str(v), str(v).replace("_", " ")) for v in values)


def _flag(value):
    text = str(value)
    match = re.match(r"criterion_([\d.]+):(.*)", text)
    if match:
        return f"Criterion {match[1]}: {_flag(match[2])}"
    known = {
        "inventory_quantity_overstated": "The resource quantity claimed exceeds the total in the cited inventory records.",
        "no_supporting_evidence": "No supporting evidence was found for this requirement.",
        "closest_passage_showing_gap": "The cited passage provides context but does not satisfy the requirement.",
        "overridden_by_reviewer": "The reviewer changed this score. See the review history for the reason.",
        "deterministic": "Decided by a rule-based check.",
        "quote_rejected": "The supplied quotation could not be verified against the source.",
        "auto_fail_context_unknown": "A reviewer must confirm whether the automatic-fail rule applies in this context.",
    }
    if text in known:
        return known[text]
    if text.startswith("capped_by_") and ":" in text:
        return "Score limited by the evidence check: " + _plain(text.split(":", 1)[1]) + "."
    if text.startswith("verdict_changes_if_"):
        return "The proposed verdict is sensitive to " + text[len("verdict_changes_if_"):].replace("_", " ") + "."
    text = re.sub(r"\bcpu[_:-]?", "", text, flags=re.I)
    return _plain(text).replace("_", " ").replace(":", ": ")


def _field_name(path):
    field = str(path).rsplit(".", 1)[-1]
    return {"units": "Number of units", "buffer_hours": "Storage buffer in hours",
            "capacity_per_unit_pct": "Capacity per unit (%)",
            "units_needed": "Units needed"}.get(field, field.replace("_", " ").capitalize())


def _empty(en="None identified", ar="لا يوجد"):
    return f'<p class="empty">{_e(en)}<span class="ar" lang="ar" dir="rtl">{_e(ar)}</span></p>'


def render_assessment(record, rubric):
    from .review import LIMITATIONS, REPORT_TRANSLATION_STATUS, UI_LABELS, _bi, _exec_ar, _exec_en, report_facts

    facts = report_facts(record, rubric)
    criteria = {c["id"]: c for c in rubric.criteria}
    rows = {c["id"]: c for c in record["criteria"]}
    review = record.get("review") or {}
    estimator = record.get("estimator") or {}
    verdict = facts["verdict"]
    original = record.get("system_proposal") or {}
    demo = record.get("demo_fixture") or str(review.get("reviewer", "")).startswith("DEMO FIXTURE")

    def heading(number, key, anchor):
        return f'<section class="section" id="{anchor}"><div class="section-heading"><span class="section-number">{number:02d}</span><h2>{_bi(key)}</h2></div>'

    def badge(text, kind=""):
        return f'<span class="badge {kind}">{_e(text)}</span>'

    page = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<title>{_e(record["plan_id"])} | Plan Desk Assessment</title><style>{STYLE}</style></head><body>',
            '<a class="skip" href="#summary">Skip to assessment</a><main class="wrap">',
            '<header class="masthead"><div><p class="eyebrow">ADCMC / Khalifa University AI Innovation Challenge 02</p>',
            f'<h1>{_bi("title")}</h1></div><div class="identity"><strong>{_e(record["plan_id"])}</strong>',
            f'Plan version {_e(record["plan_version"])}<br>Rubric {_e(record["rubric_version"])}</div></header>',
            f'<div class="metadata"><span><b>Assessment reference</b> {_e(str(record.get("run_id", "Not recorded")).removeprefix("CPU-"))}</span><span><b>Evaluation reference date</b> {_e(_date(record.get("computed_at")))}</span><span><b>Format</b> English / Arabic</span></div>']
    if demo:
        page.append('<aside class="notice demo-notice"><strong>DEMONSTRATION REVIEW</strong><p>This copy illustrates the review workflow. The recorded sign-off is a demonstration fixture and is not a real approval.</p></aside>')
    if record.get("official_scorecard", True) is False:
        page.append(f'<aside class="notice"><strong>{_bi("experimental")}</strong><p>A human reviewer must confirm the findings and issue the final decision.</p></aside>')
    links = [("summary", "Overview"), ("checks", "Key checks"), ("conditions", "Required actions"), ("domains", "Domain scores"), ("criteria", "All criteria"), ("review", "Review history"), ("method", "Method and limits")]
    page.append('<nav class="nav" aria-label="Report sections">' + ''.join(f'<a href="#{anchor}">{label}</a>' for anchor, label in links) + '</nav>')

    page.append(heading(1, "executive", "summary"))
    final = review.get("verdict_final")
    final_html = _bi(final) if final in UI_LABELS else _bi("awaiting")
    page.append(f'<div class="summary-grid"><div class="summary-cell summary-score"><span class="label">{_bi("total")}</span><div class="score-big">{_number(facts["total"])} <small>/ 100</small></div><span class="caption" style="color:inherit">Weighted rubric score</span></div><div class="summary-cell"><span class="label">{_bi("proposed")}</span><div class="verdict {verdict.lower()}">{_bi(verdict)}</div></div><div class="summary-cell"><span class="label">{_bi("final")}</span><div class="verdict" style="font-size:21px">{final_html}</div>' + (f'<p class="caption">{_e(review["reviewer"])}</p>' if review.get("reviewer") else '') + '</div></div>')
    metrics = [(facts["n_conditions"], "Required actions", "الشروط"), (facts["n_flags"], "Facility contradictions", "تعارضات بيانات المنشآت"), (facts["n_fails"], "Automatic fails", "حالات الرسوب التلقائي"), (facts["n_review"], "Items for review", "بنود للمراجعة")]
    page.append('<div class="metrics">' + ''.join(f'<div class="metric"><strong>{n}</strong><span class="label">{en}</span><span class="ar" lang="ar" dir="rtl">{ar}</span></div>' for n, en, ar in metrics) + '</div>')
    page.append(f'<div class="bilingual"><div><p id="exec-en">{_e(_exec_en(facts))}</p></div><div><p id="exec-ar" lang="ar" dir="rtl">{_e(_exec_ar(facts))}</p></div></div>')
    rule = rubric.verdict_rules.get(verdict, {})
    page.append(f'<div class="rule"><span class="label">Applicable verdict rule</span><p>{_e(_plain(rule.get("en", "")))}<span class="ar" lang="ar" dir="rtl">{_e(rule.get("ar", ""))}</span></p></div>')
    if original.get("total") is not None:
        page.append(f'<p><strong>Review effect:</strong> original automated score {_number(original["total"])}; score after review {_number(record["total"])}. The original proposal remains in the assessment record.</p>')
    page.append('</section>')

    page.append(heading(2, "decisive", "checks"))
    page.append(f'<div class="finding"><h3>{_bi("fails")}</h3>')
    if facts["fails"]:
        for fail in facts["fails"]:
            cid = fail["criterion"]
            page.append(f'<p>{badge("Automatic fail", "critical")} <a href="#criterion-{_e(cid)}">Criterion {_e(cid)}</a>: {_e(criteria.get(cid, {}).get("text_en", ""))}<br>{_e(_plain(fail.get("reason", "")))}</p>')
    else:
        page.append(_empty("No automatic fails identified", "لا توجد حالات رسوب تلقائي"))
    page.append('</div><div class="finding"><h3>' + _bi("flags") + '</h3>')
    for flag in record.get("facility_flags", []):
        claim = flag["claim"]
        page.append(f'<p>{badge("Contradiction", "attention")} Section {_e(flag["section_ref"])} / Facility {_e(flag["asset_id"])}</p><p><strong>{_e(_field_name(claim["field"]))}</strong><br><span class="caption">Record field: {_e(claim["field"])}</span></p><div class="comparison"><div><span class="label">Plan claims</span><strong>{_e(_number(claim["value"]))}</strong></div><div><span class="label">Facility record</span><strong>{_e(_number(flag["record_value"]))}</strong></div></div><p>The plan claims {_e(_number(claim["value"]))}; the record says {_e(_number(flag["record_value"]))}. An unresolved facility contradiction caps the proposed verdict at Conditional.</p>')
    if not record.get("facility_flags"):
        page.append(_empty("No facility contradictions identified", "لا توجد تعارضات في بيانات المنشآت"))
    page.append('</div><div class="finding"><h3>' + _bi("inventory") + '</h3>')
    findings = record.get("inventory_findings") or []
    for finding in findings:
        for unit in finding.get("possible_overstatement", []):
            claims = finding.get("claimed_by_unit", {}).get(unit, [])
            total = finding.get("totals_by_unit", {}).get(unit)
            page.append(f'<p>{badge("Quantity mismatch", "attention")} Section {_e(finding["ref"])}</p><div class="comparison"><div><span class="label">Claimed supply</span><strong>{_e(", ".join(_number(n) for n in claims))} <small>{_e(_plain(unit))}</small></strong></div><div><span class="label">Cited inventory total</span><strong>{_e(_number(total))} <small>{_e(_plain(unit))}</small></strong></div></div><p class="caption">Inventory records: {_e(", ".join(finding.get("records", [])))}</p>')
    inventory = facts["inventory"]
    for cid, cap in inventory.items():
        page.append(f'<p><a href="#criterion-{_e(cid)}">Criterion {_e(cid)}</a>: score limited to {_e(cap[0])} of 4 because {_e(_plain(cap[1]))}.</p>')
    if not inventory and not findings:
        page.append(_empty("No inventory discrepancies identified", "لا توجد تعارضات في المخزون"))
    page.append('</div></section>')

    page.append(heading(3, "conditions", "conditions"))
    page.append('<p class="lead">Required corrections for the plan owner. Responsibility and deadlines must be confirmed by the reviewer.</p>')
    conditions = record.get("conditions") or []
    if conditions:
        page.append('<ol class="actions">')
        for condition in conditions:
            cid = condition.get("criterion")
            c = criteria.get(cid, {})
            tag = f'<a href="#criterion-{_e(cid)}">Criterion {_e(cid)}</a>' if cid else 'Facility correction'
            owner = condition.get("owner") or "Awaiting assignment"
            due = condition.get("due") or "Awaiting deadline"
            page.append(f'<li><span class="caption">{tag}</span><p>{_e(_plain(condition["text"]))}</p>' + (f'<span class="ar" lang="ar" dir="rtl">{_e(c["condition_ar"])}</span>' if c.get("condition_ar") else '') + f'<div class="assignments"><span><b>Owner:</b> {_e(owner)}</span><span><b>Due date:</b> {_e(due)}</span></div></li>')
        page.append('</ol>')
    else:
        page.append(_empty("No conditions generated", "لا توجد شروط"))
    page.append('</section>')

    page.append(heading(4, "domains", "domains"))
    page.append('<p class="lead">Each domain is scored out of 100. Scores below 60 miss the Pass threshold; a domain below 40 prevents a Conditional verdict under this rubric.</p><div class="table-wrap"><table><thead><tr><th class="domain-id">No.</th><th class="domain-name">Domain / المجال</th><th class="domain-score">Score</th><th class="domain-state">Threshold status</th></tr></thead><tbody>')
    for domain in rubric.domains:
        did = domain["id"]
        value = record["domain_scores"].get(did)
        if value is None:
            continue
        label = "Below 40" if value < 40 else ("Below 60" if value < 60 else "60 or above")
        kind = "critical" if value < 40 else ("attention" if value < 60 else "")
        width = max(0, min(100, float(value)))
        page.append(f'<tr><td>{_e(did)}</td><td><a href="#domain-{_e(did)}"><strong>{_e(domain["name_en"])}</strong></a><span class="ar" lang="ar" dir="rtl">{_e(domain["name_ar"])}</span></td><td class="domain-score">{_number(value)}<span class="bar" aria-hidden="true"><span class="{"low" if value < 60 else ""}" style="width:{width}%"></span></span></td><td>{badge(label, kind)}</td></tr>')
    page.append('</tbody></table></div></section>')

    page.append(heading(5, "criteria", "criteria"))
    page.append('<p class="lead">All criteria are shown below, grouped by domain. Each entry separates the final score, the rubric anchor, the source quotation and the assessment explanation.</p><div class="legend"><span>0 - Absent</span><span>1 - Mentioned</span><span>2 - Described</span><span>3 - Specified</span><span>4 - Specified and evidenced</span></div>')
    for domain in rubric.domains:
        did = domain["id"]
        page.append(f'<div class="domain-group" id="domain-{_e(did)}"><h3>{_e(did)}. {_e(domain["name_en"])}</h3><span class="ar" lang="ar" dir="rtl">{_e(domain["name_ar"])}</span></div>')
        for requirement in rubric.criteria:
            if requirement["domain"] != did or requirement["id"] not in rows:
                continue
            cid = requirement["id"]
            row = rows[cid]
            score = row["score"] if row["score"] is not None else row.get("score_exact")
            ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
            judge = row.get("judge_assessment") or {}
            anchor = requirement.get("anchors", {}).get(str(score), {})
            page.append(f'<article class="criterion" id="criterion-{_e(cid)}"><div class="criterion-head"><div class="criterion-title"><span class="criterion-id">CRITERION {_e(cid)}</span><h4>{_e(requirement["text_en"])}</h4><span class="ar" lang="ar" dir="rtl">{_e(requirement["text_ar"])}</span></div><div class="mark"><strong>{_e(_number(score))}</strong><small> / 4</small><span class="mark-label">FINAL SCORE</span></div></div><div class="criterion-body">')
            if anchor:
                page.append(f'<div class="anchor"><strong>Rubric anchor for this score:</strong> {_e(_plain(anchor.get("en", "")))}<span class="ar" lang="ar" dir="rtl">{_e(anchor.get("ar", ""))}</span></div>')
            if row.get("quote"):
                role = ev.get("role")
                state = "Context passage - does not establish the requirement" if role in ("closest_passage_showing_gap", "no_supporting_evidence") else ("Source text matched" if ev.get("quote_check") == "ok" else "Quotation supplied in assessment")
                page.append(f'<div class="evidence-meta">Section {_e(row.get("section_ref", "Not recorded"))} | {_e(state)}</div><blockquote class="quote">{_e(row["quote"])}</blockquote>')
            else:
                no_quote = "This criterion was decided by a rule-based check." if ev.get("role") == "deterministic" else "No supporting quotation was found for this requirement."
                page.append(f'<p class="muted">{no_quote}</p>')
            explanation = []
            if ev.get("supports"):
                explanation.append("Evidence identified: " + _facet_list(ev["supports"]) + ".")
            if ev.get("missing_core"):
                explanation.append("Required elements not identified: " + _facet_list(ev["missing_core"]) + ".")
            if not explanation and judge.get("reason"):
                explanation.append(_flag(judge["reason"]))
            if judge.get("score") is not None:
                explanation.append(f"Initial model score: {_number(judge['score'])} of 4. Final score: {_number(score)} of 4.")
            elif row.get("judge_scores"):
                explanation.append("Judge scores: " + ", ".join(_number(s) for s in row["judge_scores"]) + ".")
            if explanation:
                page.append('<p class="reason"><strong>Assessment explanation</strong><br>' + _e(" ".join(explanation)) + '</p>')
            flags = [flag for flag in row.get("flags", []) if flag != "deterministic"]
            if flags:
                page.append('<ul class="criterion-notes">' + ''.join(f'<li>{_e(_flag(flag))}</li>' for flag in flags) + '</ul>')
            page.append('</div></article>')
    page.append('</section>')

    page.append(heading(6, "review_flags", "attention"))
    flags = record.get("review_flags") or []
    page.append('<ul class="plain-list">' + ''.join(f'<li>{_e(_flag(flag))}</li>' for flag in flags) + '</ul>' if flags else _empty("No additional review items", "لا توجد بنود إضافية للمراجعة"))
    page.append('<h3 style="margin:24px 0 12px">' + _bi("assumptions") + '</h3>')
    assumptions = record.get("untested_assumptions") or []
    page.append('<p class="caption">These statements are copied from the plan. They are assumptions to validate, not established facts.</p>')
    page.extend(f'<blockquote class="quote">{_e(item)}</blockquote>' for item in assumptions)
    if not assumptions:
        page.append(_empty("No untested assumptions extracted", "لم تستخرج افتراضات غير مختبرة"))
    page.append('</section>')

    page.append(heading(7, "overrides", "review"))
    signoff = review.get("signoff")
    if signoff:
        page.append(f'<div class="signoff"><strong>{"Demonstration sign-off" if demo else "Reviewer sign-off recorded"}</strong><p>{_e(signoff["reviewer"])}<br>{_e(_date(signoff.get("at")))}<br>Final verdict: {_e(signoff["verdict_final"])}</p></div>')
    else:
        page.append(_empty("No sign-off recorded. A named reviewer must issue the final decision.", "لم يسجل اعتماد نهائي. يجب أن يصدر المراجع البشري القرار النهائي."))
    for action in review.get("overrides", []):
        cid = action.get("criterion", "")
        name = {"score_override": "Score changed", "condition_assigned": "Condition assigned", "dismiss_automatic_fail": "Automatic fail dismissed"}.get(action.get("kind"), "Review action")
        change = f' from {_number(action["from"])} to {_number(action["to"])}' if "from" in action and "to" in action else ''
        page.append(f'<div class="audit"><strong>{_e(name)} - {_e(cid)}{_e(change)}</strong><p>{_e(_plain(action.get("reason", "")))}</p><div class="caption">{_e(action.get("reviewer") or review.get("reviewer") or "Reviewer not recorded")} | {_e(_date(action.get("at")))}</div></div>')
    if not review.get("overrides"):
        page.append('<p class="muted">No reviewer changes have been recorded.</p>')
    page.append('</section>')

    page.append(heading(8, "method", "method"))
    checks = record.get("record_checks") or {}
    exp = checks.get("experimental_schema") or record.get("experimental_schema_check") or {}
    official_check = checks.get("official_schema") or record.get("scorecard_schema_check") or {}
    n_judges = len(record.get("judges") or [])
    method = "Ordinal logistic regression with rule-based checks" if "ordinal" in str(estimator.get("method", "")) else "Trained scoring model with rule-based checks"
    fields = [("Scoring approach", method), ("Model configuration", estimator.get("configuration") or "Not recorded"), ("Scoring judges", str(n_judges)), ("Language assessed", "English" if record.get("language_assessed") == "en" else record.get("language_assessed", "Not recorded")), ("Training plans", ", ".join(estimator.get("training_groups") or []) or "Not recorded"), ("Excluded training plans", ", ".join(estimator.get("excluded_groups") or []) or "None recorded"), ("Assessment format", "Validated" if exp.get("valid") else ("Validation issues recorded" if exp.get("valid") is False else "Not checked")), ("Official scorecard format", "Validated" if official_check.get("valid") else ("Does not meet the two-judge minimum" if official_check.get("valid") is False and n_judges < 2 else "Validation issues recorded" if official_check.get("valid") is False else "Not checked"))]
    page.append('<dl class="facts">' + ''.join(f'<dt>{_e(key)}</dt><dd>{_e(value)}</dd>' for key, value in fields) + '</dl>')
    if estimator.get("plan_in_training_groups"):
        page.append('<p class="method-note"><strong>Training overlap:</strong> this plan was included in the model training data. Its result is not an independent evaluation.</p>')
    page.append('<p class="method-note"><strong>Traceability:</strong> the JSON assessment retains the complete model, source-file and code fingerprints, original diagnostics and review history.</p>')
    page.append('<div class="limits-block"><h3 style="margin:24px 0 12px">' + _bi("limitations") + '</h3><ul class="plain-list">')
    if record.get("official_scorecard", True) is False:
        page.append('<li>This release uses one scoring model. The challenge requires at least two independent model families; acceptance of a single-model exception has not been confirmed.</li>')
    page.extend(f'<li>{_e(_plain(en))}<span class="ar" lang="ar" dir="rtl">{_e(ar)}</span></li>' for en, ar in LIMITATIONS)
    page.append('</ul></div></section><footer class="footer"><p>Plan Desk Assessment | Read-only assessment report | Use Ctrl+P to print or save as PDF.</p>')
    page.append(f'<p>{_e(REPORT_TRANSLATION_STATUS)}</p></footer></main></body></html>')
    return "\n".join(page)
