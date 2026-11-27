"""cpu-0.4 contracts: linked anchor facts (relations.py), symmetric anchor
bounds, domain-interaction model and the declared selection rule.
Behaviour only; measured quality is in EXPERIMENTS.md (D40/E40+)."""

from fractions import Fraction

import pytest

from pda.evidence import extract
from pda.relations import anchor_bounds, relational_features


def plan(sections):
    return {"plan_id": "PLN-TST-998", "version": "t", "language": "en", "annexes": [],
            "sections": [{"section_ref": r, "heading": h, "text": t} for r, h, t in sections]}


def rel(cid, sections):
    pe = extract(plan(sections))
    f, facts = relational_features(pe, cid, list(range(len(pe.sentences))))
    return f, facts, anchor_bounds(cid, f, facts)


# ------------------------------------------------------------- 3.5 escalation

def test_measurable_escalation_with_authority_and_recipient():
    f, facts, (lo, hi, why, span) = rel("3.5", [("3.2", "Escalation", "The Director General notifies the national emergency authority duty desk within 1 hour when attendances exceed 200 per day.")])
    assert (f["rel_esc_condition"], f["rel_esc_measurable"], f["rel_esc_authority"], f["rel_esc_recipient"]) == (1, 1, 1, 1)
    assert (lo, hi) == (2, 4) and span["ref"] == "3.2"


def test_condition_without_measure_supports_anchor_2_only():
    f, _, (lo, hi, _, _) = rel("3.5", [("3.2", "Escalation", "The national emergency authority is notified when the situation exceeds local capacity.")])
    assert f["rel_esc_condition"] == 1 and f["rel_esc_measurable"] == 0 and (lo, hi) == (2, 4)


def test_vague_mention_is_capped_at_anchor_1():
    f, _, (lo, hi, why, _) = rel("3.5", [("3.2", "Escalation", "National escalation will be considered as appropriate.")])
    assert f["rel_esc_mention"] == 1 and (lo, hi) == (0, 1)  # hedged: no condition counts


def test_negated_condition_never_supports_a_floor():
    f, _, (lo, hi, _, _) = rel("3.5", [("3.2", "Escalation", "The plan does not escalate to the national authority when attendances exceed 200 per day.")])
    assert lo == 0 and hi == 1


def test_no_escalation_is_capped_at_0():
    _, _, (lo, hi, _, _) = rel("3.5", [("3.2", "Notification", "The Duty Officer informs all entities within 30 minutes.")])
    assert (lo, hi) == (0, 0)


# ---------------------------------------------------------- per-level coverage

def test_level_coverage_counts_only_levels_with_their_element():
    f, facts, _ = rel("3.3", [("3.1", "Activation levels", "Level 1 is declared by the Duty Officer when rain is forecast. Level 2 is declared when water reaches 0.3 m. Level 3 is declared when underpasses close.")])
    assert facts["levels"] == ["1", "2", "3"] and facts["levels_covered"] == ["1"] and abs(f["rel_level_cov"] - 1 / 3) < 1e-9


def test_trigger_floor_needs_an_assertive_trigger():
    _, _, (lo, _, _, _) = rel("3.2", [("3.1", "Activation levels", "Level 1 is declared when 20 mm of rain or more is forecast.")])
    assert lo == 2
    _, _, (lo, _, _, _) = rel("3.2", [("3.1", "Activation levels", "Level 1 is declared as needed.")])
    assert lo == 0


def test_timing_coverage_counts_t_minus_tokens():
    f, _, _ = rel("7.4", [("3.3", "Phase 1: Forecast", "At T-72 hours the Harbour Master alerts vessels. Vessels leave port. At T-24 hours the port closes.")])
    assert abs(f["rel_timing_cov"] - 2 / 3) < 1e-9


# ------------------------------------------------------- bounds in finalize

def test_bounds_raise_and_lower_symmetrically_but_code_wins(ds, cfg_base):
    import copy
    from pda.cpu_model import finalize
    cfg, _ = cfg_base
    prec = {"facts": {"found_fails": [], "caps": {"3.5": [1, "code cap for the test"]}, "facility_flags": [], "inventory_sentences": [], "cpu": {"unagreed_mutual_aid": [], "scenario": {"share_registered": None, "registered": [], "scenario_counts": {}}, "availability": [], "forecastable": True, "outside_help": True}},
            "rows": []}
    rows = []
    for c in ds.rubric.criteria:
        b = {"floor": 0, "ceiling": 4, "why": "", "span": None}
        if c["id"] == "3.5":
            b = {"floor": 2, "ceiling": 4, "why": "condition stated", "span": {"ref": "3.2"}}
        if c["id"] == "3.2":
            b = {"floor": 2, "ceiling": 4, "why": "trigger stated", "span": {"ref": "3.1"}}
        if c["id"] == "6.5":
            b = {"floor": 0, "ceiling": 1, "why": "test ceiling", "span": None}
        feats = {"fac_key_missing": 0.0, "fac_core_region": 1.0, "fac_absent": 0.0, "fac_must3_missing": 0.0, "fac_count_cap": 4.0, "fac_sequence_violations": 0.0, "rule_level": 3.0}
        rows.append({"cid": c["id"], "det": None, "features": feats, "bounds": b})
    prec["rows"] = rows
    preds = {c["id"]: 3 for c in ds.rubric.criteria} | {"3.2": 1, "6.5": 4, "3.5": 3}
    fin = finalize(prec, preds, ds.rubric, cfg, "apply", ("bounds",))
    assert fin["criteria"]["3.2"]["score"] == 2 and any(f.startswith("anchor_floor_2") for f in fin["criteria"]["3.2"]["flags"])  # raised to the anchor its evidence defines
    assert fin["criteria"]["6.5"]["score"] == 1  # lowered symmetrically
    assert fin["criteria"]["3.5"]["score"] == 1  # a code cap (1) beats the anchor floor (2)
    without = finalize(prec, preds, ds.rubric, cfg, "apply", ())
    assert without["criteria"]["3.2"]["score"] == 1  # bounds are opt-in


def test_domain_interaction_model_shapes(ds, cfg_base, tmp_path):
    import copy
    import numpy as np
    from pathlib import Path
    from pda.cpu_experiments import Env
    from pda.cpu_model import LearnedModel
    from pda.evaluation import GoldStore
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path / "fc")
    root = Path(__file__).resolve().parent.parent
    env = Env(ds, cfg, base, GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(root / "splits" / "gold_split.json")), tmp_path)
    rows = [r for r in env.dev_rows("heading")["PLN-FLD-011"]["rows"] if r["det"] is None]
    y = [env.labels["PLN-FLD-011"]["scores"][r["cid"]] for r in rows]
    m = LearnedModel(kind="ordinal", C=0.1, inter_domain=0.3).fit(rows, y)
    base_m = LearnedModel(kind="ordinal", C=0.1).fit(rows, y)
    assert m._matrix(rows, fit=False).shape[1] > base_m._matrix(rows, fit=False).shape[1]
    assert set(np.asarray(m.predict(rows))) <= {0, 1, 2, 3, 4}


def test_selection_rule_keeps_control_without_a_safe_improvement():
    from pda.cpu_experiments import select_pareto

    def s(name, fp=0, strict=0, defects=11, rob=95, tp=2, sysf=2, rec=1.0, qwk=0.88, tmae=1.5, conf=None):
        return {"config": conf or {"name": name}, "false_pass": {"count": fp}, "over_strict": {"count": strict}, "defects_met": defects, "robustness_ok": rob, "auto_fail": {"tp": tp, "system": sysf, "recall": rec}, "pooled": {"qwk": qwk}, "total_mae": tmae}

    ctl = s("v3-ord-C0.1")
    assert select_pareto([ctl, s("a", tmae=1.2, qwk=0.87)])["config"]["name"] == "v3-ord-C0.1"  # QWK fell
    assert select_pareto([ctl, s("b", tmae=1.2, qwk=0.90, strict=1)])["config"]["name"] == "v3-ord-C0.1"  # extra refusal
    assert select_pareto([ctl, s("c", tmae=1.2, qwk=0.90, sysf=3)])["config"]["name"] == "v3-ord-C0.1"  # extra unsupported fail
    assert select_pareto([ctl, s("d", tmae=1.3, qwk=0.89), s("e", tmae=1.2, qwk=0.885)])["config"]["name"] == "e"


