"""End-to-end pipeline mechanics with scripted judges (not a model-accuracy test)."""

import copy  # config copies
import json  # outputs
import shutil  # second plan set

import pytest  # test framework

from pda.adapter import load_dataset  # adapter
from pda.pipeline import assess_plan, write_outputs  # pipeline

from .conftest import PACK  # pack path


def _oracle_table(reference):
    """Reference scores and quotes as a scripted judge's answers (mechanics only)."""
    return {c["id"]: (c["score"], c["quote"], c["section_ref"]) for c in reference["criteria"]}  # table


def _cfg(cfg):
    """Copy of the config using full-plan retrieval."""
    c = copy.deepcopy(cfg)  # do not mutate the session fixture
    c["retrieval"]["mode"] = "full"  # every section shown, so reference quotes are visible
    return c  # config


def test_oracle_pipeline_reproduces_worked_example(ds, cfg_base, reference, scripted_judge, tmp_path):
    """Scripted judges echoing the reference marks give 71.15, Conditional, schema-valid output."""
    cfg, base = cfg_base  # config
    table = _oracle_table(reference)  # oracle answers
    judges = [scripted_judge("a", "fam-a", table), scripted_judge("b", "fam-b", table)]  # two families
    card, status = assess_plan(ds, _cfg(cfg), base, "PLN-WTR-001", "0.9-review", judges)  # run
    assert card["total"] == 71.15 and card["verdict_proposed"] == "Conditional" and card["domain_scores"]["8"] == 50.0  # worked example
    assert card["facility_flags"][0]["section_ref"] == "3.2" and card["conditions"][0]["criterion"] is None  # flag first
    assert card["review"] == {"reviewer": None, "verdict_final": None, "overrides": []}  # unsigned
    assert not list(ds.schemas["scorecard"].iter_errors(card))  # schema-valid
    by = {c["id"]: c for c in card["criteria"]}  # by ID
    assert by["10.4"]["judge_scores"] == [3, 3]  # numbers agree -> judged


def test_fabricated_quote_never_reaches_scorecard(ds, cfg_base, reference, scripted_judge):
    """A judge that fabricates a quote is invalid; its mark and quote are dropped and logged."""
    cfg, base = cfg_base  # config
    table = _oracle_table(reference)  # oracle answers
    bad = dict(table)  # copy
    bad["3.2"] = (4, "the plant has two intakes", "3.2")  # fabricated quote
    judges = [scripted_judge("good", "fam-a", table), scripted_judge("bad", "fam-b", bad)]  # one liar
    card, status = assess_plan(ds, _cfg(cfg), base, "PLN-WTR-001", "0.9-review", judges)  # run
    c = next(x for x in card["criteria"] if x["id"] == "3.2")  # criterion 3.2
    assert c["judge_scores"] == [3, None] and c["score"] == 3 and "two intakes" not in json.dumps(card)  # dropped
    assert any(r["criterion"] == "3.2" and "not_found" in r["rejection"] for r in status["quote_rejections"])  # logged


def test_cached_replay_is_byte_identical(ds, cfg_base, reference, scripted_judge, tmp_path):
    """A second run from the cache writes an identical scorecard file."""
    cfg, base = cfg_base  # config
    table = _oracle_table(reference)  # oracle
    mk = lambda: [scripted_judge("a", "fam-a", table, cache=tmp_path / "c"), scripted_judge("b", "fam-b", table, cache=tmp_path / "c")]  # fresh clients, shared cache
    j1 = mk()  # first run clients
    p1 = write_outputs(*assess_plan(ds, _cfg(cfg), base, "PLN-WTR-001", "0.9-review", j1), str(tmp_path / "r1"))[0]  # first scorecard
    j2 = mk()  # second run clients
    for j in j2:  # forbid live calls
        j.replay_only = True  # replay only
    p2 = write_outputs(*assess_plan(ds, _cfg(cfg), base, "PLN-WTR-001", "0.9-review", j2), str(tmp_path / "r2"))[0]  # replayed scorecard
    assert p1.read_bytes() == p2.read_bytes()  # byte-identical
    assert sum(j.client.calls for j in j2) == 0  # no live call


def test_outage_gives_incomplete_not_zero(ds, cfg_base, scripted_judge, tmp_path):
    """Judges that never return valid JSON produce an incomplete record, never a scorecard."""
    cfg, base = cfg_base  # config
    judges = [scripted_judge("a", "fam-a", {}), scripted_judge("b", "fam-b", {})]  # scripted
    for j in judges:  # break them
        j.client._fn = lambda s, u: "service unavailable"  # malformed reply
    card, status = assess_plan(ds, _cfg(cfg), base, "PLN-HEAT-002", "1.2", judges)  # run
    assert card is None and status["status"] == "incomplete" and status["total_bounds"]["total_min"] < status["total_bounds"]["total_max"]  # honest
    paths = write_outputs(card, status, str(tmp_path))  # write
    assert paths[0].name.endswith(".incomplete.json")  # no scorecard file


def test_drafted_plan_excludes_family(ds, cfg_base, scripted_judge):
    """PLN-PRT-013 is drafted by family-B: that judge is excluded and never called."""
    cfg, base = cfg_base  # config
    judges = [scripted_judge("a", "family-A", {}), scripted_judge("b", "family-B", {}), scripted_judge("c", "family-C", {})]  # three families
    card, status = assess_plan(ds, _cfg(cfg), base, "PLN-PRT-013", "3.1", judges)  # run (dev-half plan)
    assert status["excluded_judges"] == ["b"] and judges[1].client.calls == 0  # excluded, never called
    assert {j["family"] for j in card["judges"]} == {"family-A", "family-C"}  # panel


def test_second_plan_set_loads_without_code_change(cfg_base, tmp_path):
    """A different directory with schema-conformant files loads through the same adapter."""
    cfg, base = cfg_base  # config
    root = tmp_path / "pack2"  # second plan set
    shutil.copytree(PACK, root, ignore=shutil.ignore_patterns("gold", "defects", "briefs"))  # records + rubric + schemas
    p = json.loads((root / "plans" / "PLN-WTR-001.en.json").read_text(encoding="utf-8"))  # base plan
    p.update(plan_id="PLN-NEW-900", version="1.0", drafted_by_model=None)  # a new plan identity
    (root / "plans" / "PLN-NEW-900.en.json").write_text(json.dumps(p), encoding="utf-8")  # write
    dcfg = {**cfg["dataset"], "plans": ["plans/*.json"], "plan_links": ["plan_links/plan_links.json"]}  # config only
    ds2 = load_dataset(dcfg, str(root))  # same code
    assert ("PLN-NEW-900", "1.0") in ds2.plans and ds2.quarantine == []  # loaded


def test_invalid_plan_quarantined(cfg_base, tmp_path):
    """A schema-invalid plan is quarantined with a precise error, not dropped silently."""
    cfg, base = cfg_base  # config
    root = tmp_path / "pack3"  # copy
    shutil.copytree(PACK, root, ignore=shutil.ignore_patterns("gold", "defects", "briefs"))  # records
    p = json.loads((root / "plans" / "PLN-WTR-001.en.json").read_text(encoding="utf-8"))  # plan
    del p["expiry"]  # required field removed
    (root / "plans" / "PLN-WTR-001.en.json").write_text(json.dumps(p), encoding="utf-8")  # write broken plan
    ds3 = load_dataset({**cfg["dataset"], "plans": ["plans/*.json"], "plan_links": ["plan_links/plan_links.json"]}, str(root))  # load
    q = [x for x in ds3.quarantine if x["source"].endswith("PLN-WTR-001.en.json")]  # quarantine entry
    assert q and "expiry" in q[0]["errors"][0]  # precise error
    assert "en" not in ds3.plans.get(("PLN-WTR-001", "0.9-review"), {})  # not loaded
