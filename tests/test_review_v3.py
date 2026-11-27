"""Reviewer workflow, bilingual report and demo (C12-C15).  Uses the
transparent rule estimator so these tests do not depend on a trained artifact."""

import argparse
import copy
import json
import re
from pathlib import Path

import pytest

from pda.cpu_experiments import BY_NAME, Env, assessment
from pda.cpu_model import fit_full
from pda.evaluation import GoldStore
from pda.review import REPORT_TRANSLATION_STATUS, ReviewError, apply_review, render_report

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def env(ds, cfg_base, tmp_path_factory):
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("fc_rv"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("root_rv"))


@pytest.fixture(scope="module")
def cards(env):
    conf = BY_NAME["v3-A-rule"]
    m = fit_full(env.dev_rows("heading"), env.labels, conf)
    meta = {"artifact_sha256": "sha256:" + "0" * 64}
    return {k: assessment(env, env.rows(*k, "heading"), m, conf, meta) for k in [("PLN-WTR-001", "0.9-review"), ("PLN-HEAT-002", "1.2-D07"), ("PLN-OIL-020", "0.7")]}


def test_condition_owner_and_due_are_set_by_the_reviewer_and_survive(env, cards):
    card = cards[("PLN-WTR-001", "0.9-review")]
    assert card["verdict_proposed"] in ("Pass", "Conditional") and card["conditions"]
    assert all(c["owner"] is None and c["due"] is None for c in card["conditions"])  # never filled by the system
    cid = next(c["criterion"] for c in card["conditions"] if c["criterion"])
    with pytest.raises(ReviewError):
        apply_review(card, env.ds.rubric, "A. Reviewer", conditions=[(cid, "Head of Planning", "31/01/2027")])
    r1 = apply_review(card, env.ds.rubric, "A. Reviewer", conditions=[(cid, "Head of Planning", "2027-01-31")])
    c1 = next(c for c in r1["conditions"] if c["criterion"] == cid)
    assert (c1["owner"], c1["due"]) == ("Head of Planning", "2027-01-31")
    r2 = apply_review(r1, env.ds.rubric, "A. Reviewer", overrides=[("1.1", 3, "legal review date confirmed")])  # recomputation keeps the assignment
    assert next(c for c in r2["conditions"] if c["criterion"] == cid)["owner"] == "Head of Planning"
    assert [o["kind"] for o in r2["review"]["overrides"]] == ["condition_assigned", "score_override"]


def test_signoff_is_explicit_named_and_hashed(env, cards):
    card = cards[("PLN-WTR-001", "0.9-review")]
    with pytest.raises(ReviewError):
        apply_review(card, env.ds.rubric, "A. Reviewer", signoff=True)  # no final verdict
    r = apply_review(card, env.ds.rubric, "A. Reviewer", verdict_final="Conditional", signoff=True, at="2026-11-15T00:00:00+00:00")
    so = r["review"]["signoff"]
    assert so["reviewer"] == "A. Reviewer" and so["verdict_final"] == "Conditional" and so["record_sha256_before_signoff"].startswith("sha256:")
    assert r["review_status"] == "signed_off" and card["review"]["verdict_final"] is None


def test_refusal_reasons_and_sourced_assumptions(cards, env):
    d07 = cards[("PLN-HEAT-002", "1.2-D07")]
    assert d07["verdict_proposed"] == "Refused" and any("9.2" in x for x in d07["refusal_reasons"])
    for k, card in cards.items():
        text = " ".join(u["text"] for u in env.rows(*k, "heading")["units"])
        assert all(a.rstrip(".") in text for a in card["untested_assumptions"])  # verbatim from the plan


def test_report_is_bilingual_with_identical_numbers(env, cards):
    for card in cards.values():
        page = render_report(card, env.ds.rubric)
        en = re.search(r'id="exec-en">(.*?)</p>', page, re.S).group(1)
        ar = re.search(r'id="exec-ar"[^>]*>(.*?)</p>', page, re.S).group(1)
        assert sorted(re.findall(r"\d+(?:\.\d+)?", en)) == sorted(re.findall(r"\d+(?:\.\d+)?", ar))  # same facts in both languages
        assert REPORT_TRANSLATION_STATUS.split(";")[0][:40] in page.replace("&#x27;", "'")
        for dom in env.ds.rubric.domains:
            assert dom["name_ar"] in page  # official rubric Arabic
        for c in card["criteria"]:
            if c["quote"]:
                assert c["quote"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#x27;") in page  # original-language quote, verbatim


def test_report_shows_decisive_evidence(env, cards):
    page = render_report(cards[("PLN-WTR-001", "0.9-review")], env.ds.rubric)
    assert "SA-INTAKE.units" in page and "record says 1" in page  # intake contradiction
    assert "5.2" in page and "Inventory discrepancies" in page


def test_demo_command_runs_offline(cfg_base, tmp_path, monkeypatch):
    """cpu-1.1: the demo loads the selected model's PREPARED water-excluded artifact (never v3, never a silent refit)."""
    from pda import cpu_cli
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["artifact_dir"] = str(tmp_path / "artifacts")
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path / "fc")
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "gold_split.json").write_text((ROOT / "splits" / "gold_split.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(cpu_cli, "ROOT", tmp_path)
    assert cpu_cli.cmd_cpu_train(argparse.Namespace(model=None, exclude_group="PLN-WTR-001"), cfg, base) == 0
    out = tmp_path / "demo"
    assert cpu_cli.cmd_demo(argparse.Namespace(out=str(out)), cfg, base) == 0
    rv = json.loads((out / "PLN-WTR-001.scorecard.DEMO-reviewed.json").read_text(encoding="utf-8"))
    rec = json.loads((out / "PLN-WTR-001.scorecard.json").read_text(encoding="utf-8"))
    assert rv["demo_fixture"] is True and rv["review"]["reviewer"].startswith("DEMO FIXTURE") and rv["review_status"] == "signed_off"
    assert rec["review"] == {"reviewer": None, "verdict_final": None, "overrides": []}  # the exported assessment is unreviewed
    assert rec["estimator"]["configuration"] == cfg["cpu"]["selected"] and "PLN-WTR-001" not in rec["estimator"]["training_groups"]
    assert rec["record_checks"]["experimental_schema"]["valid"] and not rec["record_checks"]["official_schema"]["valid"]
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["artifact_used"]["sha256"] == rec["estimator"]["artifact_sha256"] and prov["artifact_used"]["excluded_groups"] == ["PLN-WTR-001"]
    t = (out / "demo_transcript.txt").read_text(encoding="utf-8")
    assert "v3-ord-C0.1" not in t and "not an independent test" in t and "not_found" in t  # fabricated quote rejected on screen
    assert (out / "PLN-WTR-001.report.html").exists() and not (tmp_path / "runs" / "review").exists()  # never the real audit log


def test_condition_without_criterion_is_assignable_by_position(env, cards):
    card = cards[("PLN-WTR-001", "0.9-review")]
    assert card["conditions"][0]["criterion"] is None  # the facility-flag condition comes first
    r = apply_review(card, env.ds.rubric, "A. Reviewer", conditions=[("#1", "Water Utility Plan Owner", "2027-02-28")])
    assert (r["conditions"][0]["owner"], r["conditions"][0]["due"]) == ("Water Utility Plan Owner", "2027-02-28")
    with pytest.raises(ReviewError):
        apply_review(card, env.ds.rubric, "A. Reviewer", conditions=[("#99", "X", "2027-02-28")])
