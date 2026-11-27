"""Seven-step pipeline core: intake -> map -> checks -> judges -> aggregate -> output.

(Step 6, human review, is deferred: the `review` block is emitted empty, with
reviewer and verdict_final null until a person acts.)

Public functions
    load_config(path)                    -> (config dict, base directory)
    score_from_criteria(rubric, scores, auto_fails, facility_flags, ...)
                                         -> totals, verdict, conditions, flags
    assess_plan(dataset, cfg, base, plan_id, version, clients)
                                         -> (scorecard or None, run_status)
    write_outputs(scorecard, status, out_dir)

Outputs
    <plan>_<version>.scorecard.json   schema-valid scorecard (only when complete)
    <plan>_<version>.incomplete.json  partial record + total bounds (when not)
    <plan>_<version>.run.json         run status: versions, panel, cache stats,
                                      coverage, quote rejections, tokens, latency
"""

import hashlib  # run IDs and config hashes
import json  # outputs
import re  # assumption splitting
import tomllib  # configuration (standard library)
from datetime import datetime  # pinned evaluation time
from fractions import Fraction  # exact totals
from pathlib import Path  # paths

from . import scoring as S  # pure scoring/verdict
from .adapter import plan_units  # plan -> units
from .aggregate import aggregate_criterion  # per-criterion rules
from .checks import numbers_in, run_checks, sentences  # deterministic checks
from .judging import PROMPT_VERSION, judge_criterion, resolve_panel  # judges
from .retrieval import map_criterion  # mapping step

PIPELINE_VERSION = "core-0.1"  # bump on any change that alters outputs


def load_config(path: str) -> tuple:
    """Read a TOML config; return (cfg, base_dir) where base_dir resolves relative paths."""
    p = Path(path).resolve()  # absolute config path
    with open(p, "rb") as f:  # tomllib needs binary mode
        cfg = tomllib.load(f)  # parse
    return cfg, p.parent  # relative paths are relative to the config file


def config_hash(cfg: dict) -> str:
    """sha256 of the configuration (sorted JSON) for traceability."""
    return "sha256:" + hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()  # stable hash


def score_from_criteria(rubric, scores: dict, auto_fails: list, facility_flags: list, margin=3, facility_condition_criteria=("8.4",)) -> dict:
    """Everything that follows from final criterion scores (pure; used by the
    worked-example test with the REFERENCE scores and by the live pipeline)."""
    ds = S.domain_scores(rubric, scores)  # exact domain scores (raises if incomplete)
    total = S.total_score(rubric, ds)  # exact total
    w4 = S.weight_scored_4_pct(rubric, scores)  # exact weight-at-4 percentage
    verdict = S.propose_verdict(total, min(ds.values()), bool(auto_fails), w4, bool(facility_flags), rubric.verdict_rules)  # data-driven verdict
    return {  # exact values plus presentation values
        "domain_scores_exact": ds,  # Fractions (for tests and thresholds)
        "total_exact": total,  # Fraction
        "domain_scores": {d: S.present(v) for d, v in ds.items()},  # 2-dp display values
        "total": S.present(total),  # 2-dp display value
        "weight_scored_4_pct": S.present(w4),  # 2-dp display value
        "verdict": verdict,  # Pass / Conditional / Refused
        "conditions": S.build_conditions(rubric, scores, facility_flags, verdict, facility_condition_criteria),  # ordered conditions
        "review_flags": S.near_threshold_flags(rubric, total, ds, margin),  # near-threshold flags
    }


def format_facts(keys: list, facts: dict, plan: dict, dataset) -> str:
    """Render the code facts a criterion's judges may see, as short text lines."""
    out = []  # lines
    if "inventory" in keys:  # inventory citations and arithmetic
        cits = facts["inventory_citations"]  # every citation
        if not cits:  # nothing cited
            out.append("- The plan cites no inventory record ID (RES-xxxx).")  # explicit absence of citations
        for c in cits:  # one line per citation
            ids = (f"{c['ids'][0]} to {c['ids'][1]}" if c["range"] else c["ids"][0])  # readable form
            status = "does NOT exist in the inventory" if c["missing"] else "exists in the inventory"  # existence result
            out.append(f"- [{c['ref']}] cites {ids}: {status}" + (f" (missing: {', '.join(c['missing'])})" if c["missing"] else ""))  # line
        for f in facts["inventory_sentences"]:  # totals per citing sentence
            tot = "; ".join(f"{v:g} {u}" if v is not None else f"unknown {u}" for u, v in f["totals_by_unit"].items())  # e.g. 31500 m3/day
            line = f"- [{f['ref']}] cited records {', '.join(f['records'])} hold in total: {tot}."  # sum from code
            if f["possible_overstatement"]:  # claimed more than the records hold
                line += " The quantity the plan claims in this sentence is HIGHER than these records hold."  # code comparison
            if f["not_ready_or_limited"]:  # readiness problems
                line += f" Readiness limited/not ready: {', '.join(f['not_ready_or_limited'])}."  # code fact
            if f["verified_over_6_months_ago"]:  # stale verification dates
                line += f" Last verified more than 6 months before the evaluation date: {', '.join(f['verified_over_6_months_ago'])}."  # code fact
            out.append(line)  # add
    if "relied_on" in keys:  # facilities the plan relies on (plan_link records)
        rel = facts["relied_on_facilities"]  # list
        if not rel:  # no plan links
            out.append("- No plan_link record lists a facility this plan relies on.")  # explicit
        for r in rel:  # one per facility
            named = "is named in the plan" if r["named_in_plan"] else "is NOT named in the plan (by ID or full name)"  # naming check
            score = f"current score record: {r['score']} ({r['band']}), computed {r['score_computed_at']}" if r["score_state"] == "current" else f"score record: {r['score_state']}"  # score record
            out.append(f"- {r['asset_id']} {r['name_en'] or ''} {named}; {score}.")  # line
    if "plan_fields" in keys:  # structured plan fields
        out.append(f"- Plan field owner: {plan['owner'] if plan['owner'] is not None else 'null (none named)'}; plan field expiry: {plan['expiry'] if plan['expiry'] is not None else 'null (none set)'}.")  # schema fields
    if "outside_help" in keys:  # 9.2: outside help and agreement references
        for o in facts["outside_help"]:  # each sentence
            refs = ", ".join(o["agreement_refs"]) if o["agreement_refs"] else "NO agreement reference in this sentence"  # code finding
            out.append(f"- [{o['ref']}] mentions outside help: {refs}.")  # line (the judge reads the sentence itself in the plan text)
    if "layout" in keys:  # standard layout check
        lay = facts["layout"]  # result
        out.append(f"- Annexes present: {', '.join(a['annex_ref'] + ' ' + a['heading'] for a in plan['annexes']) or 'none'}." + (f" Missing standard annexes: {', '.join(lay['missing_annexes'])}." if lay["missing_annexes"] else ""))  # layout facts
    if "bilingual" in keys:  # language comparison
        bi = facts["bilingual"]  # result
        msg = {"numbers_agree": "Both language versions are supplied and every number agrees section by section.", "refs_differ": "Both language versions are supplied but their section structure differs.", "numbers_differ": "The language versions give different numbers.", "single_language": "Only one language version is supplied."}[bi["status"]]  # plain wording
        out.append("- " + msg)  # line
    return "\n".join(out)  # text block


def untested_assumptions(units: list) -> list:
    """Heuristic proposals (reviewer confirms): enumerated items of the
    planning-assumptions section that no exercise/event sentence evidences.

    An item counts as evidenced when every number in it appears in one
    sentence elsewhere that cites an exercise, event, test or validation.
    """
    sec = next((u for u in units if re.search(r"assumption|افتراض", u["heading"], re.I)), None)  # assumptions section
    if sec is None:  # none found
        return []  # nothing to propose
    items = [i.strip() for i in re.split(r"\(\w\)\s*", sec["text"]) if i.strip()]  # split '(a) ... (b) ...'
    evid = [s for u in units for s in sentences(u["text"]) if u is not sec and re.search(r"exercise|event|tested|validated|تمرين|حدث|اختبار", s, re.I)]  # evidence sentences
    out = []  # untested items
    for it in items:  # every assumption
        nums = numbers_in(it)  # its numbers
        evidenced = bool(nums) and any(nums <= numbers_in(s) for s in evid)  # all numbers in one evidence sentence
        if not evidenced:  # no evidence found
            out.append(it.rstrip("."))  # propose as untested
    return out  # list of strings


def _bounds(rubric, rec_by_id: dict) -> dict:
    """Total range when some criteria are incomplete: incomplete at 0 vs at 4."""
    lo = {c: (r["score_exact"] if r["score_exact"] is not None else 0) for c, r in rec_by_id.items()}  # pessimistic
    hi = {c: (r["score_exact"] if r["score_exact"] is not None else 4) for c, r in rec_by_id.items()}  # optimistic
    return {"total_min": S.present(S.total_score(rubric, S.domain_scores(rubric, lo))), "total_max": S.present(S.total_score(rubric, S.domain_scores(rubric, hi)))}  # display values


def assess_plan(dataset, cfg: dict, base: Path, plan_id: str, version: str, clients: list, run_id=None, proposals=()) -> tuple:
    """Assess one plan version end to end.  Returns (scorecard|None, run_status)."""
    rubric = dataset.rubric  # validated rubric
    langs = dataset.plans[(plan_id, version)]  # language versions of this plan
    lang = cfg["run"].get("primary_language", "en") if cfg["run"].get("primary_language", "en") in langs else sorted(langs)[0]  # assessed language
    plan = langs[lang]["plan"]  # primary plan record
    other_lang = next((l for l in sorted(langs) if l != lang), None)  # the other language, if supplied
    units = plan_units(plan)  # sections + annexes
    other_units = plan_units(langs[other_lang]["plan"]) if other_lang else None  # for the 10.4 comparison
    t_eval = datetime.fromisoformat(cfg["run"]["evaluation_time"])  # pinned clock
    links = dataset.links_for(plan_id, version)  # authoritative plan links
    facts = run_checks(plan, units, other_units, links, dataset, t_eval, proposals)  # step 3: code checks
    panel, excluded, notes = resolve_panel(clients, plan["drafted_by_model"], cfg["judging"].get("panel_size", 3))  # step 4 set-up (raises if < 2 families)
    if any(n.startswith("drafting_family_unresolved") for n in notes) and cfg["run"].get("unknown_drafting_family") == "block":  # strict provenance policy
        raise ValueError(f"drafting family {plan['drafted_by_model']!r} not mapped to any configured family")  # refuse
    terms = json.loads((base / cfg["run"]["criterion_terms"]).read_text(encoding="utf-8"))  # search terms
    meta = {"title": plan["title_ar"] if lang == "ar" else plan["title_en"], "risk_id": plan["risk_id"]}  # allowed metadata only
    fails_by = {}  # criterion -> code-found fails
    for f in facts["found_fails"]:  # group by criterion
        fails_by.setdefault(f["criterion"], []).append(f)  # append
    records, mapping = {}, {}  # criterion records and mapping provenance
    for crit in rubric.criteria:  # rubric order
        cid = crit["id"]  # ID
        det = facts["deterministic_scores"].get(cid)  # code-decided score?
        if det is not None:  # no model call needed
            records[cid] = aggregate_criterion(crit, [], deterministic=det, cap=facts["caps"].get(cid), found_fails=fails_by.get(cid, []))  # code record
            continue  # next criterion
        m = map_criterion(crit, units, terms.get(cid, {}), lang, cfg["retrieval"]["mode"], cfg["retrieval"].get("top_k", 8), cfg["retrieval"].get("top_back", 2))  # step 2: mapping
        mapping[cid] = m  # provenance
        if m["absent"]:  # nothing to point at: score 0, no model call
            records[cid] = aggregate_criterion(crit, [], absent=m["searches"], cap=facts["caps"].get(cid), found_fails=fails_by.get(cid, []))  # absence record
            continue  # next criterion
        ftext = format_facts(cfg.get("facts", {}).get(cid, []), facts, plan, dataset)  # code facts for this criterion
        judgments = [judge_criterion(j, crit, rubric, units, m["refs"], ftext, meta, lang, cfg["judging"].get("max_retries", 1), cfg["judging"].get("min_quote_words", 3)) for j in panel]  # independent calls, one per judge
        records[cid] = aggregate_criterion(crit, judgments, cap=facts["caps"].get(cid), found_fails=fails_by.get(cid, []))  # step 5 per criterion
    auto_fails = [r["automatic_fail"] for r in records.values() if r.get("automatic_fail")]  # every confirmed fail
    incomplete = [c for c, r in records.items() if r["score_exact"] is None]  # criteria without a score
    computed_at = cfg["run"]["evaluation_time"]  # pinned so a replay is byte-identical
    rid = run_id or "RA-" + hashlib.sha256(json.dumps([plan_id, version, langs[lang]["sha256"], rubric.sha256, config_hash(cfg), PIPELINE_VERSION, PROMPT_VERSION]).encode()).hexdigest()[:12]  # deterministic run ID
    all_j = [j for r in records.values() for j in r["judgments"]]  # every judgment
    attempts = [a for j in all_j for a in j["attempts"]]  # every model call attempt
    status = {  # run-status artifact (traceability)
        "run_id": rid, "plan_id": plan_id, "plan_version": version, "language_assessed": lang, "other_language": other_lang,  # identity
        "computed_at": computed_at, "pipeline_version": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION, "rubric_version": rubric.version, "rubric_sha256": rubric.sha256, "config_sha256": config_hash(cfg),  # versions
        "plan_sha256": {l: langs[l]["sha256"] for l in langs}, "plan_links_used": len(links),  # inputs
        "drafted_by_model": plan["drafted_by_model"], "panel": [j.describe() for j in panel], "excluded_judges": [j.name for j in excluded], "provenance_notes": notes,  # panel provenance
        "retrieval": cfg["retrieval"], "status": "incomplete" if incomplete else "complete", "incomplete_criteria": incomplete,  # completeness
        "coverage": {"judgments": len(all_j), "valid": sum(j["valid"] for j in all_j), "deterministic_criteria": sum(1 for r in records.values() if r["score_status"] in ("deterministic", "absent"))},  # coverage
        "quote_rejections": [{"criterion": r["id"], "judge": j["judge"], "attempt": a["attempt"], "rejection": a["rejection"]} for r in records.values() for j in r["judgments"] for a in j["attempts"] if a["rejection"]],  # every rejection logged
        "calls": {"attempts": len(attempts), "cached": sum(1 for a in attempts if a.get("cached")), "input_tokens": sum(a["usage"].get("input_tokens", a["usage"].get("prompt_tokens", 0)) or 0 for a in attempts), "output_tokens": sum(a["usage"].get("output_tokens", a["usage"].get("completion_tokens", 0)) or 0 for a in attempts), "latency_s": round(sum(a["latency_s"] or 0 for a in attempts if not a.get("cached")), 1)},  # cost drivers
        "cache": {j.name: getattr(j, "stats", None) for j in panel},  # cache hits/misses
        "facts": {k: facts[k] for k in ("outside_help", "found_fails", "caps", "facility_claims", "link_suggestions", "relied_on_facilities", "bilingual", "layout", "inventory_citations", "inventory_sentences")},  # code facts for the reviewer
        "mapping": mapping,  # mapping provenance per criterion
    }
    status["judgment_log"] = {c: [{"judge": j["judge"], "attempts": j["attempts"]} for j in records[c]["judgments"]] for c in rubric.criterion_ids}  # raw attempts (incl. rejected answers) live ONLY in the run log
    crit_out = [_public_record(records[c]) for c in rubric.criterion_ids]  # rubric order, verified content only
    if incomplete:  # no honest total: partial record only (DECISIONS C5)
        status["total_bounds"] = _bounds(rubric, records)  # range of possible totals
        status["partial_criteria"] = crit_out  # what was scored (verified content only)
        return None, status  # caller writes *.incomplete.json
    final_scores = {c: Fraction(str(r["score_exact"])) for c, r in records.items()}  # exact medians (x.5 allowed)
    res = score_from_criteria(rubric, final_scores, auto_fails, facts["facility_flags"], cfg["run"].get("near_threshold_margin", 3), tuple(cfg["run"].get("facility_condition_criteria", ["8.4"])))  # totals and verdict
    review_flags = res["review_flags"] + facts["review_flags"] + [f"criterion_{r['id']}:{fl}" for r in crit_out for fl in r["flags"] if fl in ("judge_disagreement", "fractional_median", "auto_fail_not_unanimous", "auto_fail_context_unknown")]  # plan-level attention list
    card = {  # scorecard: schema fields first, added fields after
        "plan_id": plan_id, "plan_version": version, "rubric_version": rubric.version, "run_id": rid,  # identity
        "judges": [j.describe() for j in panel],  # panel (model, family, local + extras)
        "criteria": crit_out,  # 44 criterion records
        "domain_scores": res["domain_scores"], "total": res["total"],  # scores (display precision)
        "automatic_fails": auto_fails, "facility_flags": facts["facility_flags"],  # fails and flags
        "verdict_proposed": res["verdict"],  # proposal only
        "conditions": res["conditions"],  # ordered conditions with null owner/due
        "untested_assumptions": untested_assumptions(units),  # heuristic proposals
        "review": {"reviewer": None, "verdict_final": None, "overrides": []},  # set only by a person
        "computed_at": computed_at,  # pinned
        "weight_scored_4_pct": res["weight_scored_4_pct"],  # added: Pass rule input
        "review_flags": review_flags,  # added (C12)
        "refusal_reasons": _refusal_reasons(res, auto_fails, rubric) if res["verdict"] == "Refused" else [],  # added (C11)
        "language_assessed": lang,  # added
        "provenance": {k: status[k] for k in ("pipeline_version", "prompt_version", "rubric_sha256", "config_sha256", "plan_sha256", "drafted_by_model", "excluded_judges", "provenance_notes")} | {"cache_keys": {c: [a["cache_key"] for j in records[c]["judgments"] for a in j["attempts"]] for c in rubric.criterion_ids}},  # added traceability; cache keys identify every call (hits/latency stay in run.json so replays are byte-identical)
    }
    errors = [e.message for e in dataset.schemas["scorecard"].iter_errors(card)]  # validate every output
    if errors:  # never emit an invalid scorecard
        raise ValueError(f"scorecard failed schema validation: {errors[:3]}")  # bug, not data
    return card, status  # complete


def _public_record(rec: dict) -> dict:
    """Criterion record for the scorecard: per-judge summaries without attempt
    logs, so no rejected (unverified) quote text can reach the scorecard."""
    out = {k: v for k, v in rec.items() if k != "judgments"}  # everything except the raw judgments
    out["judgments"] = [{"judge": j["judge"], "family": j["family"], "model": j["model"], "valid": j["valid"], "score": j["score"], "quote": j["quote"] if j["valid"] else None, "section_ref": j["section_ref"] if j["valid"] else None, "reason": j["reason"] if j["valid"] else None, "context_flag": j["context_flag"], "auto_fail_found": j.get("auto_fail_found"), "rejection": ":".join(j["rejection"].split(":")[:2]) if j["rejection"] else None} for j in rec["judgments"]]  # verified content only; rejection cause without the rejected text
    return out  # public record


def _refusal_reasons(res: dict, auto_fails: list, rubric) -> list:
    """Plain reasons a plan cannot reach Conditional."""
    c = rubric.verdict_rules["Conditional"]  # thresholds
    out = [f"automatic fail {a['criterion']}: {a['reason']}" for a in auto_fails]  # every fail
    if res["total_exact"] < S.as_fraction(c["min_total"]):  # total too low
        out.append(f"total {res['total']} below {c['min_total']}")  # reason
    out += [f"domain {d} at {S.present(v)} below {c['min_domain_score']}" for d, v in res["domain_scores_exact"].items() if v < S.as_fraction(c["min_domain_score"])]  # low domains
    return out  # list


def write_outputs(card, status: dict, out_dir: str) -> list:
    """Write scorecard / incomplete record and run status; return written paths."""
    d = Path(out_dir)  # output folder
    d.mkdir(parents=True, exist_ok=True)  # create
    stem = f"{status['plan_id']}_{status['plan_version']}"  # file stem
    paths = []  # written files
    if card is not None:  # complete run
        p = d / f"{stem}.scorecard.json"  # scorecard path
        p.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")  # deterministic serialisation (insertion order)
        paths.append(p)  # record
    else:  # incomplete run: never a fabricated scorecard
        p = d / f"{stem}.incomplete.json"  # partial path
        p.write_text(json.dumps({"status": "incomplete", "incomplete_criteria": status["incomplete_criteria"], "total_bounds": status["total_bounds"], "criteria": status["partial_criteria"]}, ensure_ascii=False, indent=2), encoding="utf-8")  # partial record
        paths.append(p)  # record
    p = d / f"{stem}.run.json"  # run status path
    p.write_text(json.dumps(status, ensure_ascii=False, indent=2, default=str), encoding="utf-8")  # full trace
    paths.append(p)  # record
    return paths  # list of paths
