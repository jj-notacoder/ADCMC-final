"""CPU engine contracts.

These tests check behaviour (no network or credentials, verified quotes,
fold isolation, rubric post-processing, defects, robustness edits).  They
are not accuracy claims: measured development accuracy is in
EXPERIMENTS.md, from grouped out-of-fold predictions.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pda.cpu_experiments import BY_NAME, Env, assessment, defect_checks, select
from pda.cpu_model import LearnedModel, PriorModel, finalize, fit_full, group_kfold_predict
from pda.evaluation import GoldStore
from pda.evidence import availability_vs_inventory, extract
from pda.mutations import h_numerals, h_whitespace, m_trigger_vague
from pda.text import verify_quote

ROOT = Path(__file__).resolve().parent.parent
SELECTED = "v3-ord-C0.1"


@pytest.fixture(scope="session")
def env(ds, cfg_base, tmp_path_factory):
    """Development environment with a private feature cache (no locked access)."""
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("cpu_features"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("cpu_root"))


@pytest.fixture(scope="session")
def model(env):
    """Selected configuration fitted on all development groups."""
    conf = BY_NAME[SELECTED]
    return fit_full(env.dev_rows(conf.get("mode", "heading")), env.labels, conf)


def test_labels_are_development_only(env):
    split = json.loads((ROOT / "splits" / "gold_split.json").read_text(encoding="utf-8"))
    assert set(env.labels) == set(split["development"]) | {"PLN-WTR-001"}
    assert not set(env.labels) & set(split["locked"])
    with pytest.raises(PermissionError):
        env.gold.label(split["locked"][0])


def test_assessment_quotes_are_verified_original_spans(env, model):
    conf = BY_NAME[SELECTED]
    for pid, ver in [("PLN-HEAT-002", "1.2"), ("PLN-WTR-001", "0.9-review"), ("PLN-PWR-005", "1.0")]:
        prec = env.rows(pid, ver, "heading")
        card = assessment(env, prec, model, conf, {"artifact_sha256": "sha256:" + "0" * 64})
        units = {u["ref"]: u["text"] for u in prec["units"]}
        for c in card["criteria"]:
            if c["quote"] is None:
                assert c["evidence"]["role"] in ("absent", "no_supporting_evidence", "deterministic")
                continue
            assert c["quote"] in units[c["section_ref"]]  # exact original span
            assert verify_quote(c["quote"], c["section_ref"], prec["units"], min_words=3)["valid"]
            assert c["evidence"]["supports"], "a quote must carry an element the criterion asks for"


def test_assessment_is_labelled_experimental_and_never_fakes_judges(env, model):
    prec = env.rows("PLN-HEAT-002", "1.2", "heading")
    card = assessment(env, prec, model, BY_NAME[SELECTED], {"artifact_sha256": "sha256:" + "0" * 64})
    assert card["official_scorecard"] is False and card["assessment_type"] == "cpu_experimental"
    assert len(card["judges"]) == 1 and card["judges"][0]["family"] == "cpu:linear-ordinal-logistic (scikit-learn)"  # cpu-1.1: exactly the ONE judge that scored, never a duplicated or invented second one
    assert "two independent model families" in card["competition_panel_compliance"]  # the single-model limitation is stated plainly
    assert not card["scorecard_schema_check"]["valid"] and all("is too short" in e for e in card["scorecard_schema_check"]["errors"])  # only the official two-judge minimum fails
    assert card["review"] == {"reviewer": None, "verdict_final": None, "overrides": []}
    assert all(isinstance(c["score"], int) for c in card["criteria"])  # integer marks, never x.5


def test_runtime_needs_no_network_or_credentials(tmp_path):
    script = tmp_path / "offline.py"
    script.write_text(
        "import os, socket, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "for k in list(os.environ):\n"
        "    if 'API_KEY' in k or k.startswith('ANTHROPIC'):\n"
        "        del os.environ[k]\n"
        "def refuse(*a, **k):\n"
        "    raise RuntimeError('network used')\n"
        "socket.socket.connect = refuse\n"
        "socket.create_connection = refuse\n"
        "from pda.pipeline import load_config\n"
        "from pda.adapter import load_dataset\n"
        "from pda.evaluation import GoldStore\n"
        "from pda.cpu_experiments import Env, BY_NAME, assessment\n"
        "from pda.cpu_model import fit_full\n"
        f"cfg, base = load_config({str(ROOT / 'config' / 'default.toml')!r})\n"
        f"cfg['cpu']['feature_cache_dir'] = {str(tmp_path / 'fc')!r}\n"
        "ds = load_dataset(cfg['dataset'], str(base / cfg['dataset']['root']))\n"
        f"gold = GoldStore(str(base / cfg['dataset']['root'] / 'gold' / 'gold_scores.json'), {str(ROOT / 'splits' / 'gold_split.json')!r})\n"
        f"env = Env(ds, cfg, base, gold, {str(tmp_path)!r})\n"
        "conf = BY_NAME['v3-A-rule']\n"
        "m = fit_full(env.dev_rows('heading'), env.labels, conf)\n"
        "card = assessment(env, env.rows('PLN-HEAT-002', '1.2', 'heading'), m, conf, {'artifact_sha256': 'sha256:' + '0' * 64})\n"
        "assert 'anthropic' not in sys.modules, 'the CPU path imported the API SDK'\n"
        "print(card['verdict_proposed'])\n",
        encoding="utf-8",
    )
    r = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() in ("Pass", "Conditional", "Refused")


def test_text_vectorizer_and_scaler_fit_on_training_fold_only(env):
    rows = env.dev_rows("heading")
    a, b, c = sorted(env.labels)[:3]
    train = [r for p in (a, b) for r in rows[p]["rows"] if r["det"] is None]
    y = [env.labels[r["plan_id"]]["scores"][r["cid"]] for r in train]
    held = copy.deepcopy([r for r in rows[c]["rows"] if r["det"] is None])
    for r in held:
        r["text"] += " zzheldouttoken zzheldouttoken"  # occurs only in the held-out plan
    m = LearnedModel(kind="ordinal", text=("word",)).fit(train, y)
    assert not any("zzheldouttoken" in t for t in m.vec_word_.vocabulary_)
    assert m.predict(held).shape == (len(held),)
    Xtr = np.asarray([[r["features"][k] for k in sorted(train[0]["features"])] for r in train])
    assert m.scaler_.n_samples_seen_ == len(train) and Xtr.shape[0] == len(train)


def test_ordinal_cumulative_probabilities_are_monotone_with_missing_classes(env):
    rows = [r for r in env.dev_rows("heading")["PLN-FLD-011"]["rows"] if r["det"] is None]
    y = [2 if i % 2 else 3 for i in range(len(rows))]  # classes 0, 1 and 4 never seen
    m = LearnedModel(kind="ordinal").fit(rows, y)
    P = m.cum_proba(rows)
    assert np.all(np.diff(P, axis=1) <= 1e-12)  # P(>=1) >= P(>=2) >= ...
    assert P[:, 0].min() == 1.0 and P[:, 3].max() == 0.0  # constant thresholds for the missing classes
    assert set(m.predict(rows)) <= {2, 3}


def test_code_facts_override_any_prediction(env, cfg_base):
    cfg, _ = cfg_base
    all4 = {c: 4 for c in env.ds.rubric.criterion_ids}
    d03 = finalize(env.rows("PLN-HEAT-002", "1.2-D03", "heading"), all4, env.ds.rubric, cfg, "apply", ("key", "coverage"))
    assert d03["criteria"]["10.2"]["score"] <= 1 and "10.2" in [a["criterion"] for a in d03["automatic_fails"]]
    d04 = finalize(env.rows("PLN-HEAT-002", "1.2-D04", "heading"), all4, env.ds.rubric, cfg, "apply", ())
    af = {a["criterion"]: a for a in d04["automatic_fails"]}
    assert af["5.1"]["decided_by"] == "code" and d04["criteria"]["5.1"]["score"] == 3
    d09 = finalize(env.rows("PLN-HEAT-002", "1.2-D09", "heading"), all4, env.ds.rubric, cfg, "apply", ())
    assert d09["result"]["verdict"] != "Pass"  # facility flag caps the verdict
    oil = finalize(env.rows("PLN-OIL-020", "0.7", "heading"), all4, env.ds.rubric, cfg, "apply", ())
    assert oil["criteria"]["10.1"]["score"] == 0 and oil["criteria"]["10.1"]["status"] == "deterministic"


def test_quantity_adequacy_stays_separate_from_existence(env, cfg_base):
    cfg, _ = cfg_base
    all4 = {c: 4 for c in env.ds.rubric.criterion_ids}
    prec = env.rows("PLN-WTR-001", "0.9-review", "heading")
    fin = finalize(prec, all4, env.ds.rubric, cfg, "apply", ())
    assert any(x["possible_overstatement"] for x in prec["facts"]["inventory_sentences"])  # 42,000 vs 31,500
    assert fin["criteria"]["5.2"]["score"] <= 2  # adequacy capped
    assert "5.1" not in [a["criterion"] for a in fin["automatic_fails"]]  # every cited record exists


def test_mutual_aid_without_agreement_fails_at_nonzero_score(env, cfg_base):
    cfg, _ = cfg_base
    all4 = {c: 4 for c in env.ds.rubric.criterion_ids}
    fin = finalize(env.rows("PLN-HEAT-002", "1.2-D07", "heading"), all4, env.ds.rubric, cfg, "apply", ())
    a = [x for x in fin["automatic_fails"] if x["criterion"] == "9.2"]
    assert a and a[0]["source"] == "found" and fin["criteria"]["9.2"]["score"] == 4
    base = finalize(env.rows("PLN-HEAT-002", "1.2", "heading"), all4, env.ds.rubric, cfg, "apply", ())
    assert not base["automatic_fails"] and base["result"]["verdict"] == "Pass"


def test_null_record_quantity_is_unknown_not_a_contradiction(ds):
    plan = copy.deepcopy(ds.plans[("PLN-HEAT-002", "1.2")]["en"]["plan"])
    inv = copy.deepcopy(ds.inventory)
    inv["RES-0421"]["quantity"] = None
    out = availability_vs_inventory(extract(plan), inv)
    assert not any(x["resource_id"] == "RES-0421" for x in out)
    assert not any(x["overstated"] for x in out)


def test_selected_configuration_meets_binding_defects(env):
    conf = BY_NAME[SELECTED]
    res = defect_checks(env, conf, "heading", "apply")
    assert [d["id"] for d in res if not d["ok"]] == []


def test_harmless_edits_do_not_change_scores_and_vague_triggers_do(env, model, cfg_base):
    from pda.mutations import _assess
    conf = BY_NAME[SELECTED]
    plan = env.ds.plans[("PLN-HEAT-002", "1.2")]["en"]["plan"]
    links = env.ds.links_for("PLN-HEAT-002", "1.2")
    base = _assess(env, conf, model, plan, links)
    for edit in (h_whitespace, h_numerals):
        assert _assess(env, conf, model, edit(plan), links)["scores"] == base["scores"]
    vague = _assess(env, conf, model, m_trigger_vague(plan), links)
    assert vague["scores"]["3.2"] <= 1 and "3.2" in vague["fails"]


def test_out_of_fold_predictions_never_see_their_group(env, monkeypatch):
    seen = []
    orig = PriorModel.fit

    def spy(self, rows, y):
        seen.append({r["plan_id"] for r in rows})
        return orig(self, rows, y)

    monkeypatch.setattr(PriorModel, "fit", spy)
    oof = group_kfold_predict(env.dev_rows("heading"), env.labels, {"model": "prior"})
    assert set(oof) == set(env.labels)
    for held, groups in zip(sorted(env.labels), seen):
        assert held not in groups and len(groups) == len(env.labels) - 1


def test_selection_rule_prefers_fewer_false_passes():
    def s(name, fp, defects, qwk, mae):
        return {"config": {"name": name}, "false_pass": {"count": fp}, "over_strict": {"count": 0}, "defects_met": defects, "pooled": {"qwk": qwk, "mae": mae}}

    best = select([s("a", 1, 11, 0.95, 0.1), s("b", 0, 10, 0.70, 0.3), s("c", 0, 11, 0.80, 0.2)])
    assert best["config"]["name"] == "c"


def test_train_freeze_final_eval_dry_run_on_development_plans(cfg_base, tmp_path, monkeypatch):
    """Exercises the one-shot holdout path with a FAKE split whose 'locked'
    half is two development plans, so the real locked half stays closed."""
    import argparse
    from pda import cpu_cli

    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["artifact_dir"] = str(tmp_path / "artifacts")
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path / "fc")
    split = json.loads((ROOT / "splits" / "gold_split.json").read_text(encoding="utf-8"))
    fake = {**split, "development": split["development"][2:], "locked": split["development"][:2]}
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "gold_split.json").write_text(json.dumps(fake), encoding="utf-8")
    monkeypatch.setattr(cpu_cli, "ROOT", tmp_path)
    ns = argparse.Namespace
    assert cpu_cli.cmd_cpu_train(ns(model="v3-A-rule"), cfg, base) == 0
    man = tmp_path / "frozen.json"
    assert cpu_cli.cmd_cpu_freeze(ns(out=str(man), model="v3-A-rule", selected_from="test"), cfg, base) == 0
    assert cpu_cli.cmd_cpu_final_eval(ns(frozen_manifest=str(man)), cfg, base) == 0
    rep = json.loads((tmp_path / "runs" / "cpu_final" / "final_evaluation.json").read_text(encoding="utf-8"))
    assert rep["n_plans"] == 2 and {p["plan_id"] for p in rep["per_plan"]} == set(fake["locked"])
    with pytest.raises(SystemExit):  # the holdout is evaluated once
        cpu_cli.cmd_cpu_final_eval(ns(frozen_manifest=str(man)), cfg, base)
