"""CPU engine experiments on DEVELOPMENT material only, and CPU assessments.

Configurations (CONFIGS) are compared by leave-one-group-out validation over
the labelled development groups (6 gold development plans + the WTR-001
reference).  Every held-out prediction is written with its plan/group ID,
fold, evidence and provenance (runs/cpu_dev/<config>/oof.jsonl); one summary
line per configuration goes to experiments/cpu_results.jsonl.

Selection rule (declared before the comparison was run; v1: EXPERIMENTS.md
E10, v2: E20): among non-ablation configurations, fewest development false
passes, then most binding planted-defect results met, then (v2) most
controlled-edit checks passed, then highest pooled QWK, then lowest MAE.  Model-selection CV is a development estimate, not an
untouched test: the locked half is evaluated once, after freezing.
"""

import json  # logs
import os  # process id for RAM measurement
import time  # runtime
from pathlib import Path  # paths

from .cpu_model import CPU_ENGINE_VERSION, FAMILY, as_pred, dev_labels, finalize, fit_full, group_kfold_predict, mark, plan_rows  # engine
from .evaluation import always_refused_baseline, evaluate, qwk  # metrics
from .features import FEATURE_VERSION, AnchorSpace  # features
from .evidence import EVIDENCE_VERSION  # versions
from .pipeline import _refusal_reasons, untested_assumptions  # refusal reasons and heuristic proposals (shared with the LLM path)
from .scoring import VERDICT_RANK  # verdict order
from .text import verify_quote  # the existing quote validator

ALL = ["fac", "anc", "pln", "chk", "rule", "prior"]  # every compact feature group
V1_CAPS = ["key", "coverage"]  # caps of the frozen v1 selection
V3_CAPS = ["key", "coverage", "count", "sequence"]  # cpu-0.3: typed count rule and explicit-contradiction sequence check; no af_floor
LIN = {"name": "lin", "model": "ordinal", "C": 0.1}  # panel member: linear ordinal logistic
TREE = {"name": "tree", "model": "trees", "depth": 3}  # panel member: shallow extra-trees
RULE = {"name": "rule", "model": "rule"}  # panel member: transparent facet rules
MULTI = {"name": "multi", "model": "multinomial", "C": 0.1}  # panel member: multinomial logistic (E50 C2; near-clone of LIN, error correlation 0.80)
CTRL = {"model": "ordinal", "C": 0.1, "caps": V3_CAPS}  # matched v3 control (v3-ord-C0.1)
REL = ALL + ["rel"]  # + linked anchor facts
CONFIGS = [  # engine cpu-0.4 (cpu-0.3 list preserved in archive/cpu-v3); declared in EXPERIMENTS.md E40 before running
    {"name": "v3-ord-C0.1", **CTRL},  # control, unchanged name (matched v3 champion)
    {"name": "v3-A-rule", "model": "rule"},  # rule control (also a panel member)
    {"name": "v4-ctrl-C0.03", **CTRL, "C": 0.03},  # H-reg: stronger shrinkage
    {"name": "v4-ctrl-C0.3", **CTRL, "C": 0.3},  # H-reg: weaker shrinkage (tests the compression hypothesis)
    {"name": "v4-bounds", **CTRL, "caps": V3_CAPS + ["bounds"]},  # anchor bounds only (post-processing isolated)
    {"name": "v4-rel", **CTRL, "groups": REL},  # H-rel: linked facts as features (post-processing fixed)
    {"name": "v4-rel-bounds", **CTRL, "groups": REL, "caps": V3_CAPS + ["bounds"]},  # H-rel features + anchor bounds
    {"name": "v4-lvl", **CTRL, "groups": ALL + ["lvl"]},  # Candidate B: anchor-level indicators
    {"name": "v4-rel-lvl-bounds", **CTRL, "groups": REL + ["lvl"], "caps": V3_CAPS + ["bounds"]},  # B + H-rel + bounds
    {"name": "v4-domA", **CTRL, "inter_domain": 0.3},  # Candidate A: shared slopes + shrunk domain deviations
    {"name": "v4-domA-rel-bounds", **CTRL, "groups": REL, "caps": V3_CAPS + ["bounds"], "inter_domain": 0.3},  # A + H-rel + bounds
    {"name": "v3-panel-ltr", "model": "panel", "members": [LIN, TREE, RULE], "caps": V3_CAPS, "ablation": True},  # retained panel champion (lineage-diverse); not a v4 single-model candidate
    {"name": "v5-cf", **CTRL, "cf": {"weight": 0.3}},  # E50 C1: champion + targeted counterfactual interval rows (pda/counterfactual.py), weight fixed before running
    {"name": "v5-panel-lmr", "model": "panel", "members": [LIN, MULTI, RULE], "caps": V3_CAPS},  # E50 C2: declared re-check of the post-hoc lin+multi+rule panel (exact median)
]
E50 = ["v3-ord-C0.1", "v5-cf", "v5-panel-lmr"]  # the final comparison: control + two challengers, nothing else
XP = {**CTRL, "prior_mode": "crossfit"}  # cpu-0.6 correctness repair: training rows get group cross-fitted priors (MODEL_RESEARCH_PLAN.md section 2)
CF6 = {"positives": True, "cap": 0.1, "balance": True}  # cpu-0.6 partial supervision: score-4 variants, per-parent cap 10 %, C rebalanced per head
LIN_XP, TREE_XP = {**LIN, "prior_mode": "crossfit"}, {**TREE, "prior_mode": "crossfit"}  # panel members with the repaired prior
CONFIGS += [  # engine cpu-0.6, declared in MODEL_RESEARCH_PLAN.md before running
    {"name": "v6-xp", **XP},  # K1: correctness repair only
    {"name": "v6-diag-prior-only", **XP, "groups": ["prior"], "ablation": True},  # D1: cross-fitted prior columns only
    {"name": "v6-diag-evidence-only", **XP, "groups": [g for g in ALL if g != "prior"], "ablation": True},  # D2: no prior columns
    *[{"name": f"v6-diag-null-s{i}", **XP, "permute_seed": i, "ablation": True} for i in range(5)],  # D3: label-permutation null (5 fixed seeds)
    {"name": "v6-xp-ev", **XP, "decoder": "ev"},  # A1: expected-value decoder
    {"name": "v6-xp-cf10", **XP, "cf": {"weight": 0.1, **CF6}},  # A2: partial labels, weight 0.1
    {"name": "v6-xp-cf30", **XP, "cf": {"weight": 0.3, **CF6}},  # A3: partial labels, weight 0.3
    {"name": "v6-panel-ltr-xp", "model": "panel", "members": [LIN_XP, TREE_XP, RULE], "caps": V3_CAPS, "panel": True},  # P1: repaired lin + tree + rule panel (exact median)
    {"name": "v6-ref-ev-cf10", **XP, "decoder": "ev", "cf": {"weight": 0.1, **CF6}, "refinement": True},  # declared refinement (a), weight 0.1 variant
    {"name": "v6-ref-ev-cf30", **XP, "decoder": "ev", "cf": {"weight": 0.3, **CF6}, "refinement": True},  # declared refinement (a), weight 0.3 variant
    {"name": "v6-ref-C0.3", **XP, "C": 0.3, "refinement": True},  # declared refinement (b)
]
CONFIGS += [  # engine cpu-0.7 evidence repair (REPAIR_CHECKLIST.md): same estimator and hyper-parameters as the champion
    {"name": "v7-elig", **CTRL, "mode": "heading_elig", "caps": V3_CAPS + ["eligibility"]},  # B: eligibility features + mention-only cap, retrained in every fold
    {"name": "v7-elig-legneg", **CTRL, "mode": "heading_elig_legneg", "caps": V3_CAPS + ["eligibility"], "ablation": True},  # ablation: B without the 'No. 4' negation correction (isolates E0)
]
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup (with cpu-0.7)
V7 = ["v3-ord-C0.1", "v7-elig", "v7-elig-legneg"]  # A legacy control, B repaired pipeline, ablation (v7 semantics reproduce only from archive/cpu-v7)
CONFIGS += [  # engine cpu-0.8 (MODEL_RELEASE_CHECKLIST.md): same estimator and hyper-parameters; refined eligibility (E2 distinctive shadowing, E3 negation scope, E4 empty-region ceiling)
    {"name": "v8-elig", **CTRL, "mode": "heading_elig", "caps": V3_CAPS + ["eligibility"]},  # final candidate
]
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup (with cpu-0.8)
XP_ELIG = {**XP, "mode": "heading_elig", "caps": V3_CAPS + ["eligibility"]}  # cpu-0.9 strict single: v9 evidence + group cross-fitted prior
CONFIGS += [  # engine cpu-0.9 final sprint (FINAL_SPRINT_PLAN.md); estimator settings unchanged
    {"name": "v9-elig-legacy", **CTRL, "mode": "heading_elig", "caps": V3_CAPS + ["eligibility"], "profile": "diagnostic (legacy training-inclusive prior)"},  # B1
    {"name": "v9-strict", **XP_ELIG, "profile": "STRICT_RELEASE_SINGLE"},  # R1
    {"name": "v9-strict-panel", "model": "panel", "mode": "heading_elig", "members": [LIN_XP, TREE_XP, RULE], "caps": V3_CAPS + ["eligibility"], "profile": "STRICT_RELEASE_PANEL"},  # R2: blind members, exact median, unanimous model fails
]
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup (with cpu-0.9)
CONFIGS += [  # engine cpu-1.0 (final release sprint): one narrowly repaired candidate, same members/settings as v9-strict-panel
    {"name": "v10-strict-panel", "model": "panel", "mode": "heading_elig", "members": [LIN_XP, TREE_XP, RULE], "caps": V3_CAPS + ["eligibility"], "profile": "STRICT_RELEASE_PANEL"},  # negation-scope + 10.5 lower-anchor repair
]
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup (with cpu-1.0)
CONFIGS += [  # engine cpu-1.1 (one-family single-estimator sprint, EXPERIMENTS.md V11): same estimator, prior mode and hyper-parameters as v9-strict
    # round 1 candidate 'v11-strict' (B, declaration.json) is NOT listed: the 'heading_a2' mode was amended for round 2, so B reproduces only from runs/cpu_dev/cpu-1.1/v11-strict/source_snapshot
    {"name": "v11b-strict", **XP, "mode": "heading_a2", "caps": V3_CAPS + ["eligibility", "anchor2"], "profile": "STRICT_RELEASE_SINGLE"},  # B2 (declaration_round2.json): corrected evidence with implementation fixes F1-F6
]
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup (with cpu-1.1)
V11 = ["v9-strict", "v11b-strict", "v10-strict-panel"]  # cpu-1.1 final comparison: best existing strict single (A), corrected evidence (B2), historical panel comparator (never selectable)
CONFIGS += [  # engine cpu-1.2 (corrective sprint, declared in runs/cpu_dev/cpu-1.2/declaration.json before running): same estimator and settings as v11b-strict
    {"name": "v12-strict", **XP, "mode": "heading_a3", "caps": V3_CAPS + ["eligibility", "anchor2"], "profile": "STRICT_RELEASE_SINGLE"},  # v11b-strict + scenario facts without denied hazard mentions, risk_id-located registered sentence, metadata-conflict review flag
]
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup (with cpu-1.2)
V12 = ["v11b-strict", "v12-strict"]  # cpu-1.2 bounded comparison: frozen baseline vs one corrected candidate
PROFILES = {"LEGACY_CONTROL": "v3-ord-C0.1", "STRICT_RELEASE_SINGLE": "v12-strict", "FROZEN_CPU_1_1": "v11b-strict", "HISTORICAL_STRICT_PANEL": "v10-strict-panel"}  # named profiles (cpu-1.2): the one selected single estimator (runs/cpu_dev/cpu-1.2/v12_decision.json); FROZEN_CPU_1_1 = the preserved cpu-1.1 baseline; the panel is a historical comparator only
V6_ROUND1 = ["v3-ord-C0.1", "v6-xp", "v6-diag-prior-only", "v6-diag-evidence-only"] + [f"v6-diag-null-s{i}" for i in range(5)] + ["v6-xp-ev", "v6-xp-cf10", "v6-xp-cf30", "v3-panel-ltr", "v6-panel-ltr-xp"]  # round 1 as declared (v3-panel-ltr = panel reference)
BY_NAME = {c["name"]: c for c in CONFIGS}  # lookup


class Env:
    """Loaded dataset, config, labels and cached rows shared by experiments."""

    def __init__(self, ds, cfg, base, gold, root):
        """Keep handles; rows are built lazily per region mode."""
        self.ds, self.cfg, self.base, self.gold, self.root = ds, cfg, base, gold, Path(root)  # handles
        self.labels = dev_labels(gold, base / cfg["dataset"]["root"] / "reference" / "PLN-WTR-001_reference_scores.json") if gold is not None else {}  # development labels (guarded); none on the inference-only path (cpu-1.0)
        self.anchors = AnchorSpace(ds.rubric)  # rubric-only TF-IDF space
        self._rows = {}  # (plan, version, mode) -> rows
        self._cf = {}  # (mode, weight) -> (synthetic rows by parent group, decision log)
        self.gold_refs = {pid: {c["id"]: c.get("section_ref") for c in gold.label(pid)["criteria"]} for pid in gold.ids("development")} if gold is not None else {}  # gold evidence sections (dev only), for the evidence-agreement diagnostic

    def rows(self, pid: str, version: str, mode: str) -> dict:
        """Cached plan rows."""
        k = (pid, version, mode)  # key
        if k not in self._rows:  # build once
            self._rows[k] = plan_rows(self.ds, self.cfg, self.base, pid, version, mode, self.anchors, self.base / self.cfg["cpu"]["feature_cache_dir"])  # features
        return self._rows[k]  # rows

    def dev_rows(self, mode: str) -> dict:
        """Rows of every labelled development group."""
        return {p: self.rows(p, l["version"], mode) for p, l in self.labels.items()}  # by plan

    def train_rows(self, mode: str, conf: dict) -> dict:
        """Development rows; for a counterfactual configuration each group also
        carries its own descendants under "synthetic" (E50 C1)."""
        rows = self.dev_rows(mode)  # labelled rows
        if not conf.get("cf"):  # every other configuration: unchanged
            return rows  # as before
        from .counterfactual import synthetic_rows  # lazy: only C1 needs it

        key = (mode, conf["cf"]["weight"], bool(conf["cf"].get("positives")))  # cache key
        if key not in self._cf:  # build once per environment
            self._cf[key] = synthetic_rows(self, mode, conf["cf"]["weight"], bool(conf["cf"].get("positives")))  # rows + decision log (manifest)
        syn = self._cf[key][0]  # by parent group
        return {p: {**r, "synthetic": syn.get(p, [])} for p, r in rows.items()}  # shallow copies with descendants attached


def strip_heuristics(prec: dict) -> dict:
    """Copy of plan rows without the CPU lexical heuristics (ablation)."""
    p = json.loads(json.dumps(prec))  # deep copy
    p["facts"]["cpu"]["unagreed_mutual_aid"] = []  # no 9.2 heuristic
    p["facts"]["cpu"]["timing"] = []  # no timing-contradiction check
    p["facts"]["cpu"]["scenario"]["share_registered"] = None  # no 2.1 heuristic
    p["facts"]["inventory_sentences"] = [{**x, "possible_overstatement": []} for x in p["facts"]["inventory_sentences"]]  # no 5.2 overstatement cap
    p["facts"]["cpu"]["availability"] = []  # no availability-vs-record cap
    return p  # modified copy


def evidence_for(prec: dict, final: dict) -> dict:
    """Per-criterion evidence: verified original-span quote, absence, or missing.

    The quote is the region sentence that carries the criterion's required
    elements (features.best_evidence); it is checked with the existing
    validator against its cited unit.  A low mark shows the closest passage
    together with the elements it lacks; no quote is ever generated.
    """
    out = {}  # cid -> evidence record
    for r in prec["rows"]:  # every criterion
        cid, ev, rec = r["cid"], r["evidence"], final["criteria"][r["cid"]]  # row, candidate evidence, final record
        if rec["status"] == "deterministic":  # code-decided (10.1 owner null, 10.4 language comparison)
            out[cid] = {"quote": None, "section_ref": None, "role": "deterministic", "evidence": r["det_reason"]}  # C7 convention
        elif r["features"]["fac_absent"]:  # broad search found nothing
            out[cid] = {"quote": None, "section_ref": None, "role": "absent", "evidence": {"searched_terms": "criterion_terms.json", "hits": r["absent_search"]}}  # absence convention
        elif ev is None:  # region has no sentence carrying a required element
            out[cid] = {"quote": None, "section_ref": None, "role": "no_supporting_evidence", "evidence": {"region": r["region"]}}  # reviewer flag
        else:  # candidate sentence
            chk = verify_quote(ev["quote"], ev["ref"], prec["units"], min_words=3)  # existing validator: exact text in the cited unit
            role = "supporting" if rec["score_exact"] >= 2 else "closest_passage_showing_gap"  # what the quote shows
            out[cid] = {"quote": chk["original"] if chk["valid"] else None, "section_ref": ev["ref"] if chk["valid"] else None, "role": role if chk["valid"] else "quote_rejected", "quote_check": chk["reason"], "supports": ev["supports"], "missing_core": ev["missing_core"], "hedged": ev["hedged"], "negated": ev["negated"], "evidence_type": ev.get("evidence_type", "content"), "region": r["region"]}  # verified evidence with its type
    return out  # by criterion


def plan_result(env, prec: dict, preds: dict, policy: str, heuristic_caps=()) -> tuple:
    """(final, evidence) for one plan."""
    final = finalize(prec, preds, env.ds.rubric, env.cfg, policy, heuristic_caps)  # rubric rules
    return final, evidence_for(prec, final)  # with evidence


def run_config(env, conf: dict, write: bool = True, robustness: bool = False) -> dict:
    """Grouped validation + defect checks for one configuration; returns the summary."""
    import psutil  # RAM measurement (BSD-3)

    t0 = time.perf_counter()  # runtime start
    mode, policy = conf.get("mode", env.cfg["cpu"]["region_mode"]), conf.get("policy", env.cfg["cpu"]["auto_fail_policy"])  # settings
    rows = env.train_rows(mode, conf)  # labelled development rows (+ C1 descendants)
    if conf.get("no_heuristics"):  # ablation of CPU heuristics
        rows = {p: strip_heuristics(r) for p, r in rows.items()}  # stripped copies
    oof = group_kfold_predict(rows, env.labels, conf)  # held-out marks
    nulls, fractional = 0, 0  # completeness of official integer marks (E50 gate)
    eval_rows, oof_lines, raw_pairs, ev_stats = [], [], [], {"supporting": 0, "closest_passage_showing_gap": 0, "absent": 0, "no_supporting_evidence": 0, "deterministic": 0, "quote_rejected": 0, "section_agrees_gold": 0, "gold_quoted": 0}  # collectors
    for pid in sorted(env.labels):  # each held-out group
        lab, prec = env.labels[pid], rows[pid]  # labels and rows
        final, ev = plan_result(env, prec, oof[pid], policy, tuple(conf.get("caps", ())))  # rubric rules + evidence
        res = final["result"]  # totals and verdict
        nulls += sum(1 for v in final["criteria"].values() if v["score"] is None)  # criteria without an official integer mark
        fractional += sum(1 for v in final["criteria"].values() if v["score_exact"] != int(v["score_exact"]))  # x.5 panel medians
        eval_rows.append({"plan_id": pid, "human_scores": lab["scores"], "system_scores": {c: v["score_exact"] for c, v in final["criteria"].items()}, "human_verdict": lab["verdict"], "system_verdict": res["verdict"], "human_total": lab["total"], "system_total": res["total"], "human_auto_fails": lab["auto_fails"], "system_auto_fails": [a["criterion"] for a in final["automatic_fails"]]})  # evaluation row
        for r in prec["rows"]:  # per criterion
            cid = r["cid"]  # id
            e = ev[cid]  # evidence
            ev_stats[e["role"]] += 1  # coverage counts
            gref = env.gold_refs.get(pid, {}).get(cid)  # gold evidence section (dev gold only)
            if gref and e.get("section_ref"):  # both quote something
                ev_stats["gold_quoted"] += 1  # comparable
                ev_stats["section_agrees_gold"] += int(gref == e["section_ref"])  # same section
            if r["det"] is None:  # estimator rows (model-only metrics)
                raw_pairs.append((lab["scores"][cid], mark(oof[pid][cid])))  # label, raw mark (panel: median)
            oof_lines.append({"config": conf["name"], "fold_heldout_group": pid, "plan_id": pid, "plan_version": prec["version"], "label_source": lab["source"], "criterion": cid, "label": lab["scores"][cid], "raw_mark": mark(oof[pid][cid]), "judge_marks": oof[pid][cid]["members"] if isinstance(oof[pid][cid], dict) else None, "final_score": final["criteria"][cid]["score_exact"], "status": final["criteria"][cid]["status"], "flags": final["criteria"][cid]["flags"], "automatic_fail": final["criteria"][cid]["automatic_fail"], "evidence": e})  # full provenance
    metrics = evaluate(eval_rows, env.ds.rubric)  # existing metric code
    h, s = [a for a, _ in raw_pairs], [b for _, b in raw_pairs]  # model-only pairs
    model_only = {"n": len(raw_pairs), "qwk": qwk(h, s)[0], "exact": sum(a == b for a, b in raw_pairs) / len(raw_pairs), "mae": sum(abs(a - b) for a, b in raw_pairs) / len(raw_pairs), "mean_signed_error": sum(b - a for a, b in raw_pairs) / len(raw_pairs)}  # before caps/overrides
    defects = defect_checks(env, conf, mode, policy)  # binding planted-defect results (full-fit model)
    done = [r for r in eval_rows if r["system_verdict"] in VERDICT_RANK]  # plans with verdicts
    summary = {  # experiment record
        "config": conf, "engine": CPU_ENGINE_VERSION, "feature_version": FEATURE_VERSION, "evidence_version": EVIDENCE_VERSION,  # identity
        "groups": sorted(env.labels), "n_groups": len(env.labels), "label_rows": len(env.labels) * len(env.ds.rubric.criterion_ids),  # data used
        "pooled": metrics["pooled"], "model_only": model_only, "per_domain": metrics["per_domain"], "per_criterion": metrics["per_criterion"],  # criterion metrics
        "total_mae": metrics["total_mae"], "confusion": metrics["confusion"], "false_pass": metrics["false_pass"], "over_strict": metrics["over_strict"], "verdict_exact": metrics["verdict_exact"], "auto_fail": metrics["auto_fail"],  # plan metrics
        "always_refused": always_refused_baseline(eval_rows),  # trivial conservatism diagnostic
        "per_plan": [{k: r[k] for k in ("plan_id", "human_verdict", "system_verdict", "human_total", "system_total", "human_auto_fails", "system_auto_fails")} for r in done],  # per plan
        "evidence": ev_stats, "defects": defects,  # evidence coverage and defects
        "runtime_s": round(time.perf_counter() - t0, 2), "peak_rss_mb": round(getattr(psutil.Process(os.getpid()).memory_info(), "peak_wset", psutil.Process(os.getpid()).memory_info().rss) / 2**20, 1),  # cost on this CPU
    }
    summary["defects_met"] = sum(1 for d in defects if d["ok"])  # binding results met
    summary["completeness"] = {"score_null": nulls, "fractional_final": fractional, "rows": len(oof_lines)}  # E50 gate input
    summary["low_marks"] = {"final": low_marks([(lab, r["system_scores"][c]) for r in eval_rows for c, lab in r["human_scores"].items()]), "raw_model_rows": low_marks(raw_pairs)}  # expert <= 1 detection, final system and raw estimator separately
    summary["weighted_abs_error"] = weighted_abs_error(eval_rows, env.ds.rubric)  # total error without cancellation
    summary["eval_rows"] = eval_rows  # kept for the leave-one-plan-out check (not a new metric source)
    summary["v6_diagnostics"] = v6_diagnostics(eval_rows, raw_pairs)  # confusion, error by true mark, low and score-4 detection (raw and final)
    summary["matched"] = matched_populations(oof_lines)  # cpu-0.7: raw vs final on the SAME rows, all rows, deterministic rows
    from .cli import code_hash  # code + config hash (resume safety)

    summary["code_sha256"] = code_hash()  # which code produced this summary
    if conf.get("cf"):  # C1 provenance: what was added and what was skipped
        summary["counterfactual"] = cf_summary(env, mode, conf)  # counts by template/status
    if robustness:  # controlled edits on development lineages (part of the v2 selection rule)
        from .mutations import robustness_report  # lazy: avoids a circular import

        rob = robustness_report(env, conf["name"])  # edit suite
        counted = [r for r in rob["results"] if r["applicable"] and r.get("suite", "R3") == "R3"]  # applicable R3 edits (count comparable with earlier engines)
        summary["robustness_ok"], summary["robustness_n"] = sum(r["ok"] for r in counted), len(counted)  # pass count
        r4 = [r for r in rob["results"] if r["applicable"] and r.get("suite") == "R4"]  # held-out cpu-0.6 suite
        summary["r4_ok"], summary["r4_n"] = sum(r["ok"] for r in r4), len(r4)  # pass count
        r5 = [r for r in rob["results"] if r["applicable"] and r.get("suite") == "R5"]  # cpu-0.7 developer-authored suite
        summary["r5_ok"], summary["r5_n"] = sum(r["ok"] for r in r5), len(r5)  # pass count
        summary["robustness_results"] = rob["results"]  # every edit check with before/after marks (provenance for the ledger)
        summary["robustness"] = rob["summary"]  # per edit type
    if write:  # persist logs
        out = env.root / "runs" / "cpu_dev" / CPU_ENGINE_VERSION / conf["name"]  # per-engine, per-config folder (v1 results stay where they were)
        out.mkdir(parents=True, exist_ok=True)  # create
        (out / "oof.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in oof_lines), encoding="utf-8")  # every held-out prediction
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")  # summary
    return summary  # record


DEFECT_ITEMS = [("PLN-HEAT-002", "1.2")] + [("PLN-HEAT-002", f"1.2-D{i:02d}") for i in range(1, 11)]  # Pass baseline + 10 planted defects


def defect_checks(env, conf: dict, mode: str, policy: str) -> list:
    """Binding planted-defect expectations with a model fitted on all labelled
    development groups (the HEAT-002 lineage is never a training group)."""
    rows = env.train_rows(mode, conf)  # training rows (+ C1 descendants)
    if conf.get("no_heuristics"):  # ablation
        rows = {p: strip_heuristics(r) for p, r in rows.items()}  # stripped
    model = fit_full(rows, env.labels, conf)  # full development fit
    exp = {d["plan_version"]: d for d in json.loads((env.base / env.cfg["dataset"]["root"] / "defects" / "expected_results.json").read_text(encoding="utf-8"))["defects"]}  # expectations
    out = []  # one entry per item
    for pid, v in DEFECT_ITEMS:  # baseline + defects
        prec = env.rows(pid, v, mode)  # features
        if conf.get("no_heuristics"):  # ablation
            prec = strip_heuristics(prec)  # stripped
        preds = dict(zip([r["cid"] for r in prec["rows"]], [as_pred(x) for x in model.predict(prec["rows"])]))  # marks (panel: median + members)
        final = finalize(prec, preds, env.ds.rubric, env.cfg, policy, tuple(conf.get("caps", ())))  # rubric rules
        af = {a["criterion"] for a in final["automatic_fails"]}  # fails
        verdict = final["result"]["verdict"]  # verdict
        d = exp.get(v)  # expectation (None for the baseline)
        if d is None:  # baseline: the pack calls HEAT-002 v1.2 'a plan that scores Pass'
            out.append({"id": "baseline", "expected": "Pass (starter-pack README)", "ok": verdict == "Pass", "verdict": verdict, "total": final["result"]["total"], "auto_fails": sorted(af)})  # sanity check
            continue  # next
        if d["expected_result_type"] == "automatic_fail":  # e.g. 3.2 automatic fail
            ok = d["criterion"] in af  # must be present
        elif d["expected_result_type"] == "max_score":  # e.g. 4.3 <= 1
            ok = final["criteria"][d["criterion"]]["score_exact"] <= d["max_score"]  # ceiling
        else:  # facility flag + cap
            ok = bool(prec["facts"]["facility_flags"]) and verdict != "Pass"  # flag raised and verdict capped below Pass
        out.append({"id": d["id"], "expected": d["expected_result"], "ok": ok, "verdict": verdict, "total": final["result"]["total"], "auto_fails": sorted(af), "score": final["criteria"][d["criterion"]]["score_exact"] if d.get("criterion") else None, "decided_by": [a["decided_by"] for a in final["automatic_fails"] if a["criterion"] == d.get("criterion")]})  # entry
    return out  # list


def select(summaries: list) -> dict:
    """Pre-declared selection rule (module docstring)."""
    cands = [s for s in summaries if not s["config"].get("ablation")]  # ablations are diagnostics only
    return min(cands, key=lambda s: (s["false_pass"]["count"], s["over_strict"]["count"], -s["defects_met"], -s.get("robustness_ok", 0), -(s["pooled"]["qwk"] or -1), s["pooled"]["mae"]))  # rule (v3: over-strict refusals right after false passes, so conservatism cannot win by refusing)


def _unsupported_fails(s: dict) -> int:
    """Automatic fails proposed by the system that the experts did not give."""
    return s["auto_fail"]["system"] - s["auto_fail"]["tp"]  # false fail events


def _complexity(conf: dict) -> int:
    """Number of components a configuration adds to the control (simplicity tie-break)."""
    return len(set(conf.get("groups", ALL)) - set(ALL)) + len(set(conf.get("caps", [])) - set(V3_CAPS)) + int(bool(conf.get("inter_domain"))) + len(conf.get("text", [])) + int(conf.get("decoder", "median") != "median") + int(bool(conf.get("cf")))  # added parts (cpu-0.6: decoder, partial labels)


def select_pareto(summaries: list, control: str = "v3-ord-C0.1") -> dict:
    """cpu-0.4 selection rule (declared in EXPERIMENTS.md E40 before running).

    Gate (no candidate may be worse than the matched control on any of):
    false passes, over-strict verdicts, binding defects, controlled-edit
    checks, unsupported automatic fails, automatic-fail recall.
    Improvement: total-score MAE strictly lower AND pooled QWK not lower.
    Among improving candidates: lowest total MAE, then highest QWK, then
    fewest added components.  No improving candidate -> the control stays.
    Returns the chosen summary with 'pareto' notes.
    """
    ctl = next(s for s in summaries if s["config"]["name"] == control)  # matched control
    def gate(s):  # never worse than the control on safety, defects, robustness or fails
        return s["false_pass"]["count"] <= ctl["false_pass"]["count"] and s["over_strict"]["count"] <= ctl["over_strict"]["count"] and s["defects_met"] >= ctl["defects_met"] and s.get("robustness_ok", 0) >= ctl.get("robustness_ok", 0) and _unsupported_fails(s) <= _unsupported_fails(ctl) and (s["auto_fail"]["recall"] or 0) >= (ctl["auto_fail"]["recall"] or 0)  # all conditions
    better = [s for s in summaries if not s["config"].get("ablation") and s is not ctl and gate(s) and s["total_mae"] < ctl["total_mae"] and s["pooled"]["qwk"] >= ctl["pooled"]["qwk"]]  # improving and safe
    best = min(better, key=lambda s: (s["total_mae"], -s["pooled"]["qwk"], _complexity(s["config"]))) if better else ctl  # rule
    best["pareto"] = {"control": control, "gate_passed": [s["config"]["name"] for s in summaries if gate(s)], "improving": [s["config"]["name"] for s in better]}  # provenance
    return best  # chosen


def low_marks(pairs: list) -> dict:
    """Detection of expert marks <= 1: precision and recall of system marks <= 1."""
    tp = sum(1 for h, s in pairs if h <= 1 and s <= 1)  # both low
    sys_low = sum(1 for _, s in pairs if s <= 1)  # system low
    hum_low = sum(1 for h, _ in pairs if h <= 1)  # expert low
    return {"tp": tp, "system_low": sys_low, "expert_low": hum_low, "precision": tp / sys_low if sys_low else None, "recall": tp / hum_low if hum_low else None}  # counts and rates


def _prf(pairs: list, hit) -> dict:
    """Precision, recall, F1 of a mark class defined by hit(mark) over (expert, system) pairs."""
    tp = sum(1 for h, s in pairs if hit(h) and hit(s))  # both in the class
    ns, nh = sum(1 for _, s in pairs if hit(s)), sum(1 for h, _ in pairs if hit(h))  # system / expert counts
    p, r = (tp / ns if ns else None), (tp / nh if nh else None)  # rates (None = undefined)
    return {"tp": tp, "system": ns, "expert": nh, "precision": p, "recall": r, "f1": (2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None))}  # with support


def v6_diagnostics(eval_rows: list, raw_pairs: list) -> dict:
    """cpu-0.6 scoreboard parts on the human-labelled outer-fold rows only.

    confusion[h][s]: counts of expert mark h (row) vs final system mark s
    (columns 0..4; a fractional panel median is counted in a separate
    'fractional' total, never rounded).  raw = estimator rows before caps.
    """
    pairs = [(h, float(r["system_scores"][c])) for r in eval_rows for c, h in r["human_scores"].items()]  # final (expert, system)
    conf_m = [[0] * 5 for _ in range(5)]  # integer confusion
    frac = 0  # fractional marks (not placed in the matrix)
    for h, s_ in pairs:  # fill
        if s_ == int(s_):  # integer mark
            conf_m[int(h)][int(s_)] += 1  # count
        else:  # x.5 median
            frac += 1  # reported separately
    raw_m = [[0] * 5 for _ in range(5)]  # raw estimator confusion
    for h, s_ in raw_pairs:  # estimator rows
        if s_ == int(s_):  # integer raw mark
            raw_m[int(h)][int(s_)] += 1  # count
    by_true = {str(k): {"n": sum(1 for h, _ in pairs if h == k), "mae": (sum(abs(s_ - h) for h, s_ in pairs if h == k) / max(1, sum(1 for h, _ in pairs if h == k))), "mean_signed": (sum(s_ - h for h, s_ in pairs if h == k) / max(1, sum(1 for h, _ in pairs if h == k)))} for k in range(5)}  # error by true mark
    return {"confusion_final": conf_m, "fractional_final": frac, "confusion_raw": raw_m, "error_by_true_final": by_true, "low_final": _prf(pairs, lambda m: m <= 1), "low_raw": _prf(raw_pairs, lambda m: m <= 1), "four_final": _prf(pairs, lambda m: m == 4), "four_raw": _prf(raw_pairs, lambda m: m == 4), "zero_vs_one_final": {"expert0_sys0": conf_m[0][0], "expert0_sys1": conf_m[0][1], "expert1_sys0": conf_m[1][0], "expert1_sys1": conf_m[1][1]}, "within_one_final": sum(1 for h, s_ in pairs if abs(s_ - h) <= 1) / len(pairs)}  # scoreboard parts


def matched_populations(oof_lines: list) -> dict:
    """Low-mark (expert <= 1) and score-4 detection on explicit row populations (cpu-0.7).

    model_raw    estimator rows (status not 'deterministic'), raw estimator mark
    model_final  the SAME rows after caps and code facts
    all_final    every row of every plan (complete system)
    det_final    code-decided rows alone
    Each population reports n, row IDs count, low-mark tp/fp/fn/support,
    precision/recall, mark-4 tp/fp/fn/support/precision/recall, coverage
    (rows with an integer mark / rows) and the full 0-4 confusion matrix
    (rows = expert, columns = system; fractional marks counted apart).
    """
    pops = {"model_raw": [(l["label"], float(l["raw_mark"])) for l in oof_lines if l["status"] != "deterministic"], "model_final": [(l["label"], float(l["final_score"])) for l in oof_lines if l["status"] != "deterministic"], "all_final": [(l["label"], float(l["final_score"])) for l in oof_lines], "det_final": [(l["label"], float(l["final_score"])) for l in oof_lines if l["status"] == "deterministic"]}  # populations from row IDs
    out = {}  # per population
    for name, pairs in pops.items():  # each population
        def cls(hit):  # tp/fp/fn for one mark class
            tp = sum(1 for h, s_ in pairs if hit(h) and hit(s_))  # both
            fp = sum(1 for h, s_ in pairs if not hit(h) and hit(s_))  # system only
            fn = sum(1 for h, s_ in pairs if hit(h) and not hit(s_))  # expert only
            return {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn, "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}  # counts and rates
        m = [[0] * 5 for _ in range(5)]  # confusion
        frac = 0  # fractional marks
        for h, s_ in pairs:  # fill
            if s_ == int(s_):  # integer mark
                m[int(h)][int(s_)] += 1  # count
            else:  # x.5 median
                frac += 1  # kept visible
        out[name] = {"n": len(pairs), "low_le1": cls(lambda v: v <= 1), "four": cls(lambda v: v == 4), "coverage": (len(pairs) - frac) / len(pairs) if pairs else None, "fractional": frac, "confusion": m, "exact": sum(1 for h, s_ in pairs if h == s_) / len(pairs) if pairs else None}  # population record
    return out  # populations


def plan_bootstrap(rows_a: list, rows_b: list, rubric, reps: int = 2000, seed: int = 0) -> dict:
    """Plan-level bootstrap: resample whole plans (the independent units), never
    criterion rows.  Returns the 95 % interval of pooled QWK for a and of the paired
    difference a - b (same resampled plans for both)."""
    import numpy as np  # local import (experiments only)

    rng = np.random.default_rng(seed)  # fixed seed
    ids = sorted(r["plan_id"] for r in rows_a)  # plans
    A, B = {r["plan_id"]: r for r in rows_a}, {r["plan_id"]: r for r in rows_b}  # by plan
    def pooled(rows):  # pooled QWK of a resampled set
        return qwk([h for r in rows for h in r["human_scores"].values()], [float(r["system_scores"][c]) for r in rows for c in r["human_scores"]])[0]  # kappa
    qa, dif = [], []  # replicates
    for _ in range(reps):  # resample
        pick = [ids[i] for i in rng.integers(0, len(ids), len(ids))]  # plans with replacement
        a, b = pooled([A[p] for p in pick]), pooled([B[p] for p in pick])  # both systems on the same plans
        if a is not None and b is not None:  # defined
            qa.append(a)  # replicate
            dif.append(a - b)  # paired difference
    q = lambda v, x: float(np.quantile(v, x))  # quantile
    return {"qwk_ci95": [q(qa, 0.025), q(qa, 0.975)], "diff_ci95": [q(dif, 0.025), q(dif, 0.975)], "diff_positive_share": float(np.mean(np.asarray(dif) > 0)), "reps": len(qa), "unit": "plan"}  # intervals


def select_v6(summaries: list, rubric, k0: str = "v3-ord-C0.1", k1: str = "v6-xp", panel_ref: str = "v3-panel-ltr") -> dict:
    """Declared cpu-0.6 selection policy (MODEL_RESEARCH_PLAN.md section 5)."""
    by = {s["config"]["name"]: s for s in summaries}  # by name
    base = by[k0]  # historical champion (gate reference)
    def gates(s, ref):  # hard correctness/compliance gates
        return {"false_pass": s["false_pass"]["count"] <= ref["false_pass"]["count"], "over_strict": s["over_strict"]["count"] <= ref["over_strict"]["count"], "unsupported_fails": _unsupported_fails(s) <= _unsupported_fails(ref), "fail_recall": (s["auto_fail"]["recall"] or 0) >= (ref["auto_fail"]["recall"] or 0), "defects": s["defects_met"] == len(s["defects"]), "r3": s.get("robustness_ok", 0) >= 95, "r4": s.get("r4_ok", 0) >= ref.get("r4_ok", 0), "complete": s["completeness"]["score_null"] == 0}  # all must hold
    def better(s, ref):  # improvement conditions against the reference
        a, b = _subset_metrics(s["eval_rows"], rubric), _subset_metrics(ref["eval_rows"], rubric)  # all plans
        d, e = s["v6_diagnostics"], ref["v6_diagnostics"]  # detection
        loo = sum(1 for pid in sorted(r["plan_id"] for r in ref["eval_rows"]) if _subset_metrics([r for r in s["eval_rows"] if r["plan_id"] != pid], rubric)["qwk"] > _subset_metrics([r for r in ref["eval_rows"] if r["plan_id"] != pid], rubric)["qwk"])  # leave-one-plan-out QWK wins
        cond = {"qwk_higher": a["qwk"] > b["qwk"], "wae_not_higher": a["wae"] <= b["wae"], "low_f1_not_lower": (d["low_final"]["f1"] or 0) >= (e["low_final"]["f1"] or 0), "four_f1_not_lower": (d["four_final"]["f1"] or 0) >= (e["four_final"]["f1"] or 0), "total_mae_within_0.25": a["total_mae"] <= b["total_mae"] + 0.25, "loo_6_of_7": loo >= 6}  # declared conditions
        return cond, {"challenger": a, "reference": b, "loo_wins": loo, "bootstrap": plan_bootstrap(s["eval_rows"], ref["eval_rows"], rubric)}  # with evidence
    out = {"k1_gates": gates(by[k1], base)} if k1 in by else {}  # repair gates
    ref = k1 if k1 in by and all(out["k1_gates"].values()) else k0  # round reference
    out["reference"], out["arms"] = ref, {}  # record
    for s in summaries:  # each single-model arm
        n = s["config"]["name"]  # name
        if n in (k0, k1) or s["config"].get("ablation") or s["config"].get("model") == "panel":  # controls, diagnostics, panels
            continue  # skip
        g = gates(s, base)  # hard gates
        c, ev = better(s, by[ref])  # improvement
        out["arms"][n] = {"gates": g, "conditions": c, "evidence": ev, "adopt": all(g.values()) and all(c.values())}  # decision
    win = [n for n, r in out["arms"].items() if r["adopt"]]  # passing arms
    out["single_champion"] = max(win, key=lambda n: (out["arms"][n]["evidence"]["challenger"]["qwk"], -_complexity(by[n]["config"]))) if win else ref  # best single model
    if panel_ref in by:  # complete panels, judged separately
        out["panels"] = {}  # panel decisions
        for s in summaries:  # each panel candidate
            if s["config"].get("model") == "panel" and s["config"]["name"] != panel_ref and not s["config"].get("ablation"):  # challenger panels
                g = gates(s, by[panel_ref])  # gates against the panel reference
                c, ev = better(s, by[panel_ref])  # improvement
                out["panels"][s["config"]["name"]] = {"gates": g, "conditions": c, "evidence": ev, "adopt": all(g.values()) and all(c.values())}  # decision
        pw = [n for n, r in out["panels"].items() if r["adopt"]]  # passing panels
        out["panel_champion"] = pw[0] if pw else panel_ref  # best complete panel
    out["k1_vs_k0"] = better(by[k1], base)[1] if k1 in by else None  # repair effect, reported whatever the decision
    return out  # decision with evidence


def weighted_abs_error(eval_rows: list, rubric) -> float:
    """Mean over plans of sum(criterion weight * |system - expert| / 4): the total-score error if errors could not cancel."""
    per = [sum(float(rubric.criterion_weight(c)) * abs(float(r["system_scores"][c]) - h) / 4 for c, h in r["human_scores"].items()) for r in eval_rows]  # per plan
    return sum(per) / len(per)  # mean


def cf_summary(env, mode: str, conf: dict) -> dict:
    """Counts of synthetic rows used and skipped, by template and reason."""
    from collections import Counter  # counting

    rows, log = env._cf[(mode, conf["cf"]["weight"], bool(conf["cf"].get("positives")))]  # built by train_rows
    return {"used_by_parent": {p: len(v) for p, v in rows.items()}, "used_by_template": dict(Counter(s["template"] for v in rows.values() for s in v)), "decisions": dict(Counter(f"{d.get('template', '-')}:{d['status']}" for d in log)), "log": log}  # provenance


def _subset_metrics(eval_rows: list, rubric) -> dict:
    """QWK, total MAE, low-mark detection and weighted absolute error of a subset of plans."""
    m = evaluate(eval_rows, rubric)  # existing metric code
    low = low_marks([(lab, r["system_scores"][c]) for r in eval_rows for c, lab in r["human_scores"].items()])  # final low marks
    return {"qwk": m["pooled"]["qwk"], "total_mae": m["total_mae"], "low_recall": low["recall"], "low_precision": low["precision"], "wae": weighted_abs_error(eval_rows, rubric)}  # decision inputs


def _benefit(c: dict, k: dict) -> dict:
    """E50 benefit and no-hidden-cost conditions of challenger metrics c against control metrics k."""
    low_better = (c["low_recall"] or 0) > (k["low_recall"] or 0) and (c["low_precision"] or 0) >= (k["low_precision"] or 0)  # better low-mark detection, precision kept
    total_better = c["total_mae"] < k["total_mae"]  # lower total error
    no_cost = c["qwk"] >= k["qwk"] and c["wae"] <= k["wae"]  # criterion agreement kept, no cancellation
    return {"benefit": low_better or total_better, "low_better": low_better, "total_better": total_better, "no_hidden_cost": no_cost}  # parts


def select_e50(summaries: list, rubric, nested: dict = None, control: str = "v3-ord-C0.1") -> dict:
    """Declared E50 decision rule (EXPERIMENTS.md, written before running).

    A challenger replaces the control only if: (1) the gate holds (false
    passes, over-strict verdicts, unsupported fails not higher; fail recall
    not lower; defects 11/11; edit suite not lower; no score:null and no
    fractional final marks); (2) final low-mark recall rises with precision
    kept, or total MAE falls; (3) pooled QWK is not lower and the weighted
    criterion absolute error is not higher; (4) (2) and (3) also hold with
    each plan left out; (5) the nested outer estimate of {control, C1, C2}
    is not worse than the control's LOGO QWK and total MAE.
    Returns {"chosen", "per_challenger": {name: reasons}}.
    """
    ctl = next(s for s in summaries if s["config"]["name"] == control)  # matched control
    k_all = _subset_metrics(ctl["eval_rows"], rubric)  # control, all plans
    report = {}  # reasons per challenger
    for s in summaries:  # each challenger
        if s is ctl or s["config"].get("ablation"):  # control and diagnostics
            continue  # skip
        gate = {"false_pass": s["false_pass"]["count"] <= ctl["false_pass"]["count"], "over_strict": s["over_strict"]["count"] <= ctl["over_strict"]["count"], "unsupported_fails": _unsupported_fails(s) <= _unsupported_fails(ctl), "fail_recall": (s["auto_fail"]["recall"] or 0) >= (ctl["auto_fail"]["recall"] or 0), "defects": s["defects_met"] == len(s["defects"]), "edits": s.get("robustness_ok", 0) >= ctl.get("robustness_ok", 0), "complete": s["completeness"]["score_null"] == 0 and s["completeness"]["fractional_final"] == 0}  # (1)
        c_all = _subset_metrics(s["eval_rows"], rubric)  # challenger, all plans
        full = _benefit(c_all, k_all)  # (2) + (3)
        loo = {}  # (4): each plan left out
        for pid in sorted(r["plan_id"] for r in ctl["eval_rows"]):  # plan to drop
            b = _benefit(_subset_metrics([r for r in s["eval_rows"] if r["plan_id"] != pid], rubric), _subset_metrics([r for r in ctl["eval_rows"] if r["plan_id"] != pid], rubric))  # six-plan comparison
            loo[pid] = b["benefit"] and b["no_hidden_cost"]  # both conditions
        nest_ok = None if nested is None else (nested["outer"]["pooled"]["qwk"] >= ctl["pooled"]["qwk"] and nested["outer"]["total_mae"] <= ctl["total_mae"])  # (5)
        rep_ = {"gate": gate, "gate_ok": all(gate.values()), "all_plans": {"challenger": c_all, "control": k_all, **full}, "leave_one_plan_out": loo, "loo_ok": all(loo.values()), "nested_ok": nest_ok}  # reasons
        rep_["adopt"] = rep_["gate_ok"] and full["benefit"] and full["no_hidden_cost"] and rep_["loo_ok"] and nest_ok is True  # all five
        report[s["config"]["name"]] = rep_  # store
    winners = [n for n, r in report.items() if r["adopt"]]  # passing challengers
    chosen = min(winners, key=lambda n: report[n]["all_plans"]["challenger"]["total_mae"]) if winners else control  # lowest total error among passing ones, else the control
    return {"chosen": chosen, "per_challenger": report}  # decision with reasons


def nested_outer(env, confs: list, control: str = "v3-ord-C0.1", rule: str = "total_mae") -> dict:
    """Nested grouped evaluation of the SELECTION PROCEDURE (outer LOGO over the
    development groups; inside each outer fold, an inner LOGO over the remaining
    groups chooses a configuration with the declared rule restricted to what an
    inner fold can measure: no more inner false passes / over-strict verdicts
    than the control, then lowest inner total MAE, then highest inner QWK).
    Robustness edits and defects are not re-run inside folds (cost); they are
    gates on the final choice.  Returns outer predictions' metrics and the
    configuration chosen per outer fold."""
    cf = next((c for c in confs if c.get("cf")), {})  # a counterfactual candidate, if any
    by_mode = {}  # cpu-1.1 fix: every candidate is evaluated on ITS OWN evidence mode (earlier code built every candidate's rows in the default region mode)
    for c in confs:  # each candidate's rows
        m = c.get("mode", env.cfg["cpu"]["region_mode"])  # its region mode
        if m not in by_mode:  # build once per mode
            by_mode[m] = env.train_rows(m, cf if cf.get("mode", env.cfg["cpu"]["region_mode"]) == m else {})  # development rows (+ descendants for a counterfactual candidate of that mode)
    rows_of = lambda c: by_mode[c.get("mode", env.cfg["cpu"]["region_mode"])]  # rows of one candidate
    groups = sorted(env.labels)  # outer folds
    chosen, eval_rows = {}, []  # per-fold choice and outer rows
    for held in groups:  # outer fold
        inner = {p: l for p, l in env.labels.items() if p != held}  # inner training groups
        stats = {}  # inner metrics per configuration
        for c in confs:  # each candidate
            rows = rows_of(c)  # this candidate's evidence mode
            oof = group_kfold_predict({p: rows[p] for p in inner}, inner, c)  # inner LOGO
            ev = []  # inner rows
            for p in sorted(inner):  # each inner held-out group
                fin = finalize(rows[p], oof[p], env.ds.rubric, env.cfg, c.get("policy", env.cfg["cpu"]["auto_fail_policy"]), tuple(c.get("caps", ())))  # rubric rules
                ev.append({"plan_id": p, "human_scores": inner[p]["scores"], "system_scores": {k: v["score_exact"] for k, v in fin["criteria"].items()}, "human_verdict": inner[p]["verdict"], "system_verdict": fin["result"]["verdict"], "human_total": inner[p]["total"], "system_total": fin["result"]["total"], "human_auto_fails": inner[p]["auto_fails"], "system_auto_fails": [a["criterion"] for a in fin["automatic_fails"]]})  # row
            m = evaluate(ev, env.ds.rubric)  # inner metrics
            stats[c["name"]] = (m["false_pass"]["count"], m["over_strict"]["count"], m["total_mae"], m["pooled"]["qwk"])  # selection inputs
        ctl = stats[control]  # inner control
        ok = [n for n, v in stats.items() if v[0] <= ctl[0] and v[1] <= ctl[1]]  # inner gate
        pick = max(ok, key=lambda n: (stats[n][3], -stats[n][2])) if rule == "qwk" else min(ok, key=lambda n: (stats[n][2], -stats[n][3]))  # inner rule: cpu-0.6 highest inner QWK (then lower total MAE); earlier engines lowest inner total MAE
        chosen[held] = pick  # record
        conf = next(c for c in confs if c["name"] == pick)  # chosen configuration
        rows = rows_of(conf)  # its evidence mode
        model = fit_full({p: rows[p] for p in inner}, inner, conf)  # fit on all inner groups
        preds = dict(zip([r["cid"] for r in rows[held]["rows"]], [as_pred(x) for x in model.predict(rows[held]["rows"])]))  # outer prediction
        fin = finalize(rows[held], preds, env.ds.rubric, env.cfg, conf.get("policy", env.cfg["cpu"]["auto_fail_policy"]), tuple(conf.get("caps", ())))  # rubric rules
        lab = env.labels[held]  # outer labels
        eval_rows.append({"plan_id": held, "human_scores": lab["scores"], "system_scores": {k: v["score_exact"] for k, v in fin["criteria"].items()}, "human_verdict": lab["verdict"], "system_verdict": fin["result"]["verdict"], "human_total": lab["total"], "system_total": fin["result"]["total"], "human_auto_fails": lab["auto_fails"], "system_auto_fails": [a["criterion"] for a in fin["automatic_fails"]]})  # outer row
    m = evaluate(eval_rows, env.ds.rubric)  # outer metrics
    return {"chosen_per_outer_fold": chosen, "outer": {k: m[k] for k in ("pooled", "total_mae", "verdict_exact", "false_pass", "over_strict", "auto_fail")}, "per_plan": [{k: r[k] for k in ("plan_id", "human_verdict", "system_verdict", "human_total", "system_total")} for r in eval_rows]}  # report


def assessment(env, prec: dict, model, conf: dict, estimator_meta: dict) -> dict:
    """CPU experimental assessment record for one plan (not an official scorecard).

    Fields of the scorecard schema are kept where they are valid.  For a
    single estimator `judges` stays empty (no fake judge records).  For a CPU
    panel every member that actually scored is listed with its truthful
    method lineage, and each criterion carries the members' marks; this can
    satisfy the schema STRUCTURALLY, but whether classical CPU estimators
    count as the brief's "model families" is an organiser decision
    (BLOCKED_EXTERNAL, CHECKPOINTS C08).  The schema check is recorded.
    """
    policy = conf.get("policy", env.cfg["cpu"]["auto_fail_policy"])  # fail policy
    preds = dict(zip([r["cid"] for r in prec["rows"]], [as_pred(x) for x in model.predict(prec["rows"])]))  # marks (panel: median + members)
    final, ev = plan_result(env, prec, preds, policy, tuple(conf.get("caps", ())))  # rubric rules + evidence
    res, rub = final["result"], env.ds.rubric  # totals, rubric
    single = conf.get("model") != "panel"  # cpu-1.1: one estimator = one actual judge
    judge_name = f"{conf['name']} ({conf['model']}{', C=' + str(conf['C']) if 'C' in conf else ''})"  # the one judge's identity
    rows_by = {r["cid"]: r for r in prec["rows"]}  # feature rows (deterministic reasons)
    crit = []  # criterion records (rubric order)
    for c in rub.criterion_ids:  # each criterion
        rec, e = final["criteria"][c], ev[c]  # record and evidence
        fl = list(rec["flags"]) + ([] if e["role"] in ("supporting", "deterministic", "absent") else [e["role"]])  # evidence problems become flags
        item = {"id": c, "score": rec["score"], "judge_scores": rec["judge_scores"], "score_exact": rec["score_exact"], "quote": e["quote"], "section_ref": e["section_ref"], "flags": fl, "score_status": rec["status"], "evidence": e, "automatic_fail": rec["automatic_fail"]}  # schema fields + added
        if single:  # cpu-1.1 single-judge fields: the judge's own mark, quote, section and one-line reason
            raw = None if rec["status"] == "deterministic" else int(preds[c])  # the estimator's raw mark (code-decided rows: the judge did not score)
            item["judge_scores"] = [] if raw is None else [raw]  # exactly the one judge's mark
            item["judge_assessment"] = {"judge": judge_name, "score": raw, "quote": e["quote"], "section_ref": e["section_ref"], "reason": _judge_reason(rec, e, raw, rows_by[c])}  # one-line reason built from the evidence record
        crit.append(item)  # record
    card = {  # assessment record
        "assessment_type": "cpu_experimental", "official_scorecard": False,  # what this is
        "competition_panel_compliance": ("unconfirmed: CPU panel of independently fitted classical estimators of different method lineages (median, unanimous fails); whether these count as the brief's model families needs organiser confirmation" if conf.get("model") == "panel" else "unconfirmed: one conventional-ML estimator plus deterministic checks; the brief's independent panel of >= 2 model families is not present"),  # stated, not hidden
        "plan_id": prec["plan_id"], "plan_version": prec["version"], "rubric_version": rub.version, "run_id": "CPU-" + estimator_meta["artifact_sha256"][7:19] + "-" + prec["plan_id"],  # identity
        "judges": [{"model": f"{m['name']} ({m['model']}{', C=' + str(m['C']) if 'C' in m else ''})", "family": FAMILY[m["model"]], "local": True, "fitted_independently": True, "sampling_temperature": "not_applicable (deterministic CPU estimator; no sampling, no API call)", "artifact_sha256": estimator_meta["artifact_sha256"]} for m in conf.get("members", [])] if conf.get("model") == "panel" else [], "estimator": estimator_meta,  # only judges that actually scored
        "criteria": crit, "domain_scores": res["domain_scores"], "total": res["total"],  # scores
        "automatic_fails": [{k: a[k] for k in ("criterion", "reason", "decided_by")} for a in final["automatic_fails"]], "facility_flags": prec["facts"]["facility_flags"],  # fails and flags
        "verdict_proposed": res["verdict"], "conditions": res["conditions"],  # proposal
        "refusal_reasons": _refusal_reasons(res, final["automatic_fails"], rub) if res["verdict"] == "Refused" else [],  # why a plan cannot reach Conditional (DECISIONS C11)
        "inventory_findings": [x for x in prec["facts"].get("inventory_sentences", []) if x.get("possible_overstatement")],  # presentation facts from the existing arithmetic check
        "untested_assumptions": untested_assumptions(prec["units"]),  # heuristic proposals
        "review": {"reviewer": None, "verdict_final": None, "overrides": []},  # set only by a person
        "computed_at": env.cfg["run"]["evaluation_time"], "weight_scored_4_pct": res["weight_scored_4_pct"],  # pinned clock
        "review_flags": res["review_flags"] + [f"verdict_changes_if_{x}" for x in final["verdict_sensitivity"]] + prec["facts"]["review_flags"] + [f"criterion_{c['id']}:{f}" for c in crit for f in c["flags"] if not f.startswith("capped_by_code") and f != "deterministic"],  # attention list
        "language_assessed": prec["language"], "cpu_context": final["context"], "caps_applied": final["caps"],  # heuristics used
        "evidence_coverage": {role: sum(1 for c in crit if c["evidence"]["role"] == role) for role in ("supporting", "closest_passage_showing_gap", "absent", "no_supporting_evidence", "deterministic", "quote_rejected")},  # coverage
    }
    if single:  # cpu-1.1: an honest one-judge experimental record (schemas/experimental/cpu_single_judge_scorecard.v1.schema.json)
        from .cli import code_hash  # code identity
        from .records import EXPERIMENTAL_ID, ONE_FAMILY_STATEMENT, experimental_validator, schema_errors  # versioned experimental schema

        card["experimental_schema"], card["assessment_profile"] = EXPERIMENTAL_ID, conf.get("profile", "STRICT_RELEASE_SINGLE")  # what this record is
        card["judges"] = [{"model": judge_name, "family": FAMILY[conf["model"]], "local": True, "fitted_independently": True, "sampling_temperature": "not_applicable (deterministic CPU estimator; no sampling, no API call)", "artifact_sha256": estimator_meta["artifact_sha256"]}]  # exactly ONE actual judge (never duplicated)
        card["competition_panel_compliance"] = ONE_FAMILY_STATEMENT  # stated plainly
        langs = env.ds.plans.get((prec["plan_id"], prec["version"]))  # loaded plan files, if any
        card["provenance"] = {"rubric_sha256": rub.sha256, "plan_sha256": {l: v["sha256"] for l, v in langs.items()} if langs else {"in_memory_record": "sha256:" + __import__("hashlib").sha256(json.dumps(prec["units"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()}, "code_sha256": code_hash(), "competition_eligibility": ONE_FAMILY_STATEMENT}  # plan, rubric and code provenance
        xe = schema_errors(experimental_validator(), card)  # experimental validity
        card["experimental_schema_check"] = {"id": EXPERIMENTAL_ID, "valid": not xe, "errors": xe}  # recorded
    errs = sorted({e.message for e in env.ds.schemas["scorecard"].iter_errors({k: card[k] for k in card})})  # official schema check
    card["scorecard_schema_check"] = {"valid": not errs, "errors": errs, "note": "the UNCHANGED official schema; a genuine one-judge record cannot satisfy its minimum of two judges" if single else "structural check of the experimental record against the unchanged official schema"}  # official validity is reported, never claimed
    return card  # record


def _judge_reason(rec: dict, e: dict, raw, row: dict) -> str:
    """One-line reason for the single judge's mark, built only from the evidence record."""
    if raw is None:  # code-decided
        return "decided by a deterministic check: " + str(row.get("det_reason") or "code fact")  # e.g. owner null, language comparison
    sup, miss = ", ".join(e.get("supports") or []) or "none", ", ".join(e.get("missing_core") or []) or "none"  # anchor elements
    caps = [f.split(":", 1)[1] for f in rec["flags"] if f.startswith("capped_by_")]  # ceilings applied after the estimate
    head = {"absent": "nothing found by the broad search", "no_supporting_evidence": "no region sentence carries a required element"}.get(e.get("role"), f"anchor elements present: {sup}; missing: {miss}")  # evidence summary
    return f"estimate {raw}; {head}" + (f"; final {int(rec['score_exact'])} after ceiling: {caps[0]}" if caps else "")  # one line
