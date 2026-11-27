"""cpu-0.5 contracts (EXPERIMENTS.md E50): targeted counterfactual training
rows (challenger C1) and the declared two-challenger comparison.
Behaviour only; measured quality is in EXPERIMENTS.md E50."""

import inspect

import numpy as np
import pytest

from pda import mutations
from pda.counterfactual import NOT_USED, TEMPLATES, apply_template, residual
from pda.cpu_experiments import BY_NAME, E50, _benefit, low_marks
from pda.cpu_model import LearnedModel, _aux, group_kfold_predict


def plan(sections):
    return {"plan_id": "PLN-TST-997", "version": "t", "language": "en", "annexes": [],
            "sections": [{"section_ref": r, "heading": h, "text": t} for r, h, t in sections]}


def rows(values, cid="9.3"):
    return [{"cid": cid, "domain": cid.split(".")[0], "features": {"fac_x": float(v), "fac_y": float(v % 2)}} for v in values]


# ------------------------------------------------- training/evaluation separation

def test_training_templates_are_disjoint_from_the_evaluation_edit_suite():
    train = {cid for t in TEMPLATES for cid, _, _ in t["targets"]}
    evaluation = {m[3] for m in mutations.MUTATIONS if m[3]}
    assert train and not train & evaluation  # different criteria
    src = inspect.getsource(mutations)
    assert not any(t["mention"] in src for t in TEMPLATES)  # different wording
    assert set(NOT_USED) == {"4.2", "9.2"}  # recorded exclusions


def test_template_removes_the_element_and_adds_only_a_generic_mention():
    p = plan([("1", "Records", "The Operations Centre keeps a decision log in the city system; records are kept for 5 years."), ("2", "Purpose", "This plan covers floods.")])
    t = next(t for t in TEMPLATES if t["name"] == "cf_records_mention")
    v = apply_template(t, p)
    assert "log" not in v["sections"][0]["text"] and v["sections"][0]["text"].endswith(t["mention"])
    assert v["sections"][1] == p["sections"][1] and p["sections"][0]["text"].startswith("The Operations")  # other units and the original untouched
    assert residual(v, t["targets"][0][2], t["mention"]) == []


def test_template_not_applicable_and_residual_evidence_are_detected():
    t = next(t for t in TEMPLATES if t["name"] == "cf_records_mention")
    assert apply_template(t, plan([("1", "Purpose", "This plan covers floods.")])) is None
    v = apply_template(t, plan([("1", "Records", "Records are kept."), ("2", "Phase 2", "Decisions are written in the decision book; the book is held for 5 years.")]))
    assert residual(v, r"held for \d", t["mention"])  # a residual sentence makes the bound ambiguous


# ------------------------------------------------------------- fold isolation

def test_descendants_of_a_held_out_group_never_train():
    rb = {"A": {"rows": [], "synthetic": [{"parent": "A"}]}, "B": {"rows": [], "synthetic": [{"parent": "B"}]}}
    conf = {"cf": {"weight": 0.3}}
    assert [s["parent"] for s in _aux(rb, ["B"], conf)] == ["B"]
    rb["B"]["synthetic"].append({"parent": "A"})  # a mis-filed descendant
    with pytest.raises(ValueError):
        _aux(rb, ["B"], conf)
    assert _aux(rb, ["B"], {}) is None  # other configurations get no aids


def test_counterfactual_configuration_without_synthetic_rows_refuses():
    lab = {p: {"scores": {"9.3": s}} for p, s in (("A", 1), ("B", 3), ("C", 2))}
    rb = {p: {"rows": [{**rows([i])[0], "det": None}]} for i, p in enumerate("ABC")}
    with pytest.raises(ValueError):
        group_kfold_predict(rb, lab, {"model": "ordinal", "C": 0.1, "groups": ["fac"], "cf": {"weight": 0.3}})


# ------------------------------------------------------------ interval fitting

def test_empty_aux_is_exactly_the_control_fit():
    r, y = rows(range(40)), [v % 5 for v in range(40)]
    a = LearnedModel(groups=("fac",), C=0.1).fit(r, y)
    b = LearnedModel(groups=("fac",), C=0.1).fit(r, y, aux=[])
    assert np.array_equal(a.cum_proba(r), b.cum_proba(r))


def test_upper_bounded_rows_lower_only_the_thresholds_above_the_bound():
    r, y = rows(range(40)), [min(4, v // 8) for v in range(40)]
    probe = rows([30])
    base = LearnedModel(groups=("fac",), C=0.1).fit(r, y).cum_proba(probe)[0]
    aux = [{"row": rows([30])[0], "lo": 0, "hi": 1, "weight": 0.3} for _ in range(10)]
    cf = LearnedModel(groups=("fac",), C=0.1).fit(r, y, aux=aux).cum_proba(probe)[0]
    assert cf[1] < base[1] and cf[2] < base[2]  # P(>=2), P(>=3) pushed down
    assert abs(cf[0] - base[0]) < 1e-12  # P(>=1) undetermined by '0 or 1': row left out of that threshold


def test_interval_rows_need_the_ordinal_estimator():
    with pytest.raises(ValueError):
        LearnedModel(kind="ridge", groups=("fac",)).fit(rows(range(10)), [v % 5 for v in range(10)], aux=[{"row": rows([1])[0], "lo": 0, "hi": 1, "weight": 0.3}])


# ------------------------------------------------------------- declared rule

def test_e50_set_is_control_plus_two_challengers():
    assert E50 == ["v3-ord-C0.1", "v5-cf", "v5-panel-lmr"]
    assert BY_NAME["v5-cf"]["cf"] == {"weight": 0.3} and BY_NAME["v5-cf"]["C"] == BY_NAME["v3-ord-C0.1"]["C"]
    assert [m["model"] for m in BY_NAME["v5-panel-lmr"]["members"]] == ["ordinal", "multinomial", "rule"]


def test_lower_total_error_bought_with_kappa_or_cancellation_is_not_a_benefit():
    k = {"qwk": 0.88, "total_mae": 1.5, "low_recall": 0.5, "low_precision": 0.8, "wae": 3.0}
    assert not _benefit({**k, "total_mae": 1.2, "qwk": 0.87}, k)["no_hidden_cost"]  # kappa lower
    assert not _benefit({**k, "total_mae": 1.2, "wae": 3.2}, k)["no_hidden_cost"]  # errors cancel
    ok = _benefit({**k, "low_recall": 0.6}, k)
    assert ok["benefit"] and ok["no_hidden_cost"]
    assert low_marks([(0, 1), (1, 2), (3, 1), (4, 4)]) == {"tp": 1, "system_low": 2, "expert_low": 2, "precision": 0.5, "recall": 0.5}


