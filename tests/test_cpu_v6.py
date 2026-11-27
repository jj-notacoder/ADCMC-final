"""cpu-0.6 contracts (MODEL_RESEARCH_PLAN.md): metric definition, group
cross-fitted priors, decoder, partial-label weighting, null diagnostic,
template separation.  Behaviour only; measured quality is in EXPERIMENTS.md."""

import inspect

import numpy as np
import pytest

from pda import counterfactual, mutations
from pda.cpu_experiments import plan_bootstrap, v6_diagnostics
from pda.cpu_model import LearnedModel, _cap_synthetic, _permute_within_criterion, group_kfold_predict
from pda.evaluation import qwk


def rows(groups, cid="9.3"):
    """One row per (group, value): plan_id = group, a single evidence column."""
    return [{"plan_id": g, "cid": cid, "domain": cid.split(".")[0], "det": None, "features": {"fac_x": float(v)}} for g, v in groups]


# ------------------------------------------------------------- G02 metric

def textbook_qwk(h, s, k=5):
    O = np.zeros((k, k))
    for a, b in zip(h, s):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def test_integer_qwk_equals_the_textbook_five_class_formula():
    rng = np.random.default_rng(0)
    for _ in range(20):
        h = rng.integers(0, 5, 60)
        s = np.clip(h + rng.integers(-1, 2, 60), 0, 4)
        assert abs(qwk(list(h), list(s))[0] - textbook_qwk(h, s)) < 1e-12


def test_missing_classes_do_not_compress_distances():
    # only marks 0 and 4 occur: the distance stays 4 steps, not 1
    h, s = [0, 0, 4, 4], [0, 4, 4, 0]
    assert abs(qwk(h, s)[0] - textbook_qwk(np.array(h), np.array(s))) < 1e-12
    assert qwk([3, 3], [3, 3])[0] is None  # no expected disagreement: undefined, not 1


# ------------------------------------------------------ G03 grouped encoder

def test_crossfit_encoding_of_a_group_ignores_its_own_labels():
    r = rows([("A", 0), ("B", 1), ("C", 2)])
    m = LearnedModel(groups=("fac", "prior"), prior_mode="crossfit")
    enc1 = m._crossfit_priors(r, np.array([1, 3, 4]))
    enc2 = m._crossfit_priors(r, np.array([4, 3, 4]))  # only A's label changed
    assert enc1[0] == enc2[0]  # A's own encoding unchanged
    assert enc1[0]["mean"]["9.3"] == 3.5  # mean of B and C only
    assert enc1[1] != enc2[1]  # B's encoding does see A


def test_crossfit_needs_two_groups():
    with pytest.raises(ValueError):
        LearnedModel(groups=("fac", "prior"), prior_mode="crossfit").fit(rows([("A", 0), ("A", 1)]), [1, 3])


def test_held_out_labels_never_change_their_own_fold():
    groups = "ABCDEF"
    rb = {g: {"rows": rows([(g, i), (g, i + 1)], "9.3") + rows([(g, 2 * i)], "9.1")} for i, g in enumerate(groups)}
    lab = {g: {"scores": {"9.3": i % 5, "9.1": (i + 2) % 5}} for i, g in enumerate(groups)}
    conf = {"model": "ordinal", "C": 0.1, "groups": ["fac", "prior"], "prior_mode": "crossfit"}
    a = group_kfold_predict(rb, lab, conf)
    lab2 = {**lab, "A": {"scores": {"9.3": 4, "9.1": 0}}}  # outer-validation labels of A changed
    b = group_kfold_predict(rb, lab2, conf)
    assert a["A"] == b["A"]


def test_inference_rows_use_the_all_group_encoder():
    r = rows([("A", 0), ("B", 1), ("C", 2)])
    m = LearnedModel(groups=("fac", "prior"), prior_mode="crossfit").fit(r * 2, [1, 3, 4] * 2)
    assert abs(m.prior_["mean"]["9.3"] - 8 / 3) < 1e-12  # all training groups


# ----------------------------------------------------------- decoder

def test_expected_value_decoder_rounds_the_expected_mark():
    r = rows([(g, v) for g, v in zip("ABCDEFGHIJ" * 4, range(40))])
    y = [min(4, v // 8) for v in range(40)]
    m = LearnedModel(groups=("fac",), decoder="ev").fit(r, y)
    cum = m.cum_proba(r)
    assert np.array_equal(m.predict(r), np.clip(np.floor(cum.sum(1) + 0.5), 0, 4))
    assert set(m.predict(r)) <= {0, 1, 2, 3, 4}
    assert np.all(np.diff(cum, axis=1) <= 1e-12)  # cumulative probabilities stay monotone


# ------------------------------------------------- partial labels and null

def test_synthetic_weight_is_capped_per_parent():
    rb = {"A": {"rows": [{"det": None}] * 10}, "B": {"rows": [{"det": None}] * 10}}
    aux = [{"parent": "A", "weight": 0.3}] * 20 + [{"parent": "B", "weight": 0.1}] * 2
    out = _cap_synthetic(aux, rb, 0.1)
    assert abs(sum(a["weight"] for a in out if a["parent"] == "A") - 1.0) < 1e-12  # 6.0 capped to 10 % of 10
    assert [a["weight"] for a in out if a["parent"] == "B"] == [0.1, 0.1]  # below the cap: unchanged


def test_permutation_null_keeps_each_criterions_labels():
    train = [({"cid": c}, v) for c, v in [("1.1", 0), ("1.1", 3), ("1.1", 4), ("2.1", 1), ("2.1", 2)]]
    out = _permute_within_criterion(train, 0)
    for c in ("1.1", "2.1"):
        assert sorted(v for r, v in out if r["cid"] == c) == sorted(v for r, v in train if r["cid"] == c)


def test_positive_template_needs_the_element_absent():
    p = {"sections": [{"heading": "Records", "text": "The centre keeps a decision log."}], "annexes": []}
    t = next(t for t in counterfactual.POSITIVE if t["target"] == "9.3")
    v = counterfactual.add_element(t, p)
    assert v["sections"][0]["text"].endswith(t["add"]) and p["sections"][0]["text"] == "The centre keeps a decision log."
    assert counterfactual.add_element(t, v) is None  # already present: 4 not entailed


def test_training_and_held_out_templates_do_not_share_wording_or_criteria():
    train_text = [t["mention"] for t in counterfactual.TEMPLATES] + [t["add"] for t in counterfactual.POSITIVE]
    mut_src = inspect.getsource(mutations)
    assert not any(w in mut_src for w in train_text)
    cf_src = inspect.getsource(counterfactual)
    for name, fn, *_ in mutations.MUTATIONS_R4:
        assert name not in cf_src
    assert "r4_" not in cf_src


def test_inference_modules_never_read_gold_labels():
    from pda import checks, evidence, features, relations, structured
    for mod in (checks, evidence, features, relations, structured, counterfactual):
        src = inspect.getsource(mod)
        assert "GoldStore" not in src and "gold_scores" not in src


# ----------------------------------------------------------- scoreboard

def test_bootstrap_resamples_plans_and_diagnostics_never_round_half_marks():
    from fractions import Fraction
    r = [{"plan_id": p, "human_scores": {"1": h, "2": (h + 1) % 5}, "system_scores": {"1": h, "2": (h + 1) % 5}} for p, h in zip("ABCD", range(4))]
    b = plan_bootstrap(r, r, None, reps=50)
    assert b["diff_ci95"] == [0.0, 0.0] and b["unit"] == "plan"
    d = v6_diagnostics([{"human_scores": {"1": 2, "2": 1}, "system_scores": {"1": Fraction(5, 2), "2": 1}}], [(1, 1)])
    assert d["fractional_final"] == 1 and sum(map(sum, d["confusion_final"])) == 1


def test_linked_facts_reach_the_estimator_only_when_their_group_is_selected():
    from pda.cpu_model import _compact
    r = [{"cid": "3.5", "features": {"fac_a": 1.0, "rel_esc_measurable": 1.0, "pln_n": 2.0}}, {"cid": "3.5", "features": {"fac_a": 0.0, "rel_esc_measurable": 0.0, "pln_n": 2.0}}]
    with_rel = _compact(r, ("fac", "rel"), None)
    assert with_rel.tolist() == [[1.0, 1.0], [0.0, 0.0]]  # sorted names: fac_a, rel_esc_measurable (values unchanged)
    assert _compact(r, ("fac",), None).tolist() == [[1.0], [0.0]]  # absent when the group is off


def test_prediction_refuses_rows_with_other_feature_columns():
    r = rows([(g, v) for g, v in zip("ABCD" * 3, range(12))])
    m = LearnedModel(groups=("fac",)).fit(r, [v % 5 for v in range(12)])
    bad = [{**x, "features": {"fac_x": 1.0, "fac_z": 0.0}} for x in r[:2]]
    with pytest.raises(ValueError):
        m.predict(bad)
    old = LearnedModel(groups=("fac",)).fit(r, [v % 5 for v in range(12)])
    del old.cols_  # a model saved before cpu-0.6 has no stored columns: still loads and predicts
    assert len(old.predict(r)) == 12


def test_cold_and_warm_feature_cache_give_identical_rows(ds, cfg_base, tmp_path):
    from pda.cpu_model import plan_rows
    from pda.features import AnchorSpace
    cfg, base = cfg_base
    anchors = AnchorSpace(ds.rubric)
    cold = plan_rows(ds, cfg, base, "PLN-FOG-019", "1.2", "heading", anchors, tmp_path)  # computed and written
    warm = plan_rows(ds, cfg, base, "PLN-FOG-019", "1.2", "heading", anchors, tmp_path)  # read back
    none = plan_rows(ds, cfg, base, "PLN-FOG-019", "1.2", "heading", anchors, None)  # never cached
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert cold == warm == none


