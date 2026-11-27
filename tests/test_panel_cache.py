"""Panel rules (families, drafting exclusion, isolation) and the call cache."""

import pytest  # test framework

from pda.judging import build_prompt, resolve_panel  # panel and prompts
from pda.models import ModelError, make_client  # config-driven clients

from .conftest import units_of  # helper


def test_two_families_required(scripted_judge):
    """Two models of one family are one family; a single family is refused."""
    a1, a2 = scripted_judge("a1", "fam-a", {}), scripted_judge("a2", "fam-a", {})  # same family
    with pytest.raises(ValueError):  # single-family panel not allowed
        resolve_panel([a1, a2], None)  # resolve
    b = scripted_judge("b", "fam-b", {})  # second family
    panel, _, _ = resolve_panel([a1, a2, b], None)  # resolve
    assert [j.name for j in panel] == ["a1", "b"]  # duplicate family skipped


def test_drafting_family_excluded(scripted_judge):
    """The drafting family never judges; a third family keeps the panel at two."""
    a, b, c = scripted_judge("a", "family-A", {}), scripted_judge("b", "family-B", {}), scripted_judge("c", "family-C", {})  # three families
    panel, excluded, notes = resolve_panel([a, b, c], "family-A")  # plan drafted by family-A
    assert [j.name for j in panel] == ["b", "c"] and [j.name for j in excluded] == ["a"] and notes == []  # excluded
    with pytest.raises(ValueError):  # only one family left
        resolve_panel([a, b], "family-B")  # resolve
    _, _, notes = resolve_panel([a, b, c], "family-Z")  # unknown label
    assert notes == ["drafting_family_unresolved:family-Z"]  # recorded, not hidden


def test_prompts_are_blind_and_identical(ds, rubric):
    """Every judge receives the same prompt, with no plan ID, file name, status or scores."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # units
    plan = ds.plans[("PLN-WTR-001", "0.9-review")]["en"]["plan"]  # plan
    sysp, user = build_prompt(rubric.criterion("3.2"), rubric, u, ["3.1", "3.2"], "", {"title": plan["title_en"], "risk_id": plan["risk_id"]})  # prompt
    for banned in ("PLN-WTR-001", ".json", "submitted", "gold", "reference_scores", "defect", "71.15", "Conditional"):  # leakage tokens
        assert banned not in user and banned not in sysp  # absent
    assert "[3.1] Activation levels and triggers" in user and "[1.1]" not in user  # only mapped sections


def test_prompt_order_plan_first(ds, rubric):
    """Plan block precedes the criterion block; the delimiter is shared with the provider client."""
    from pda import judging, models  # both modules
    assert judging.CRITERION_DELIMITER == models.CRITERION_DELIMITER  # one delimiter
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # units
    _, a = build_prompt(rubric.criterion("3.2"), rubric, u, [x["ref"] for x in u], "", {"title": "T", "risk_id": "R"})  # 3.2 prompt
    _, b = build_prompt(rubric.criterion("6.4"), rubric, u, [x["ref"] for x in u], "", {"title": "T", "risk_id": "R"})  # 6.4 prompt
    assert a.split(judging.CRITERION_DELIMITER)[0] == b.split(judging.CRITERION_DELIMITER)[0]  # identical cacheable prefix


def test_model_swap_by_config():
    """A new model is added by a config table only."""
    c = make_client({"name": "x", "provider": "openai_compatible", "base_url": "http://localhost:9/v1", "model": "some-open-model", "family": "open-x", "local": True})  # config dict
    assert c.describe()["model"] == "some-open-model" and c.params["temperature"] == 0  # deterministic settings


def test_cache_replay_and_invalidation(scripted_judge, tmp_path):
    """Identical call replays from disk; changed prompt or model misses; replay-only refuses misses."""
    j = scripted_judge("a", "fam-a", {}, cache=tmp_path / "c")  # cached judge
    p = "x\nPlan sections:\n[1.1] H\nSome text here for a quote.\nReturn the JSON for criterion 1.1 now."  # prompt
    r1, r2 = j.complete("s", p), j.complete("s", p)  # same call twice
    assert r1["text"] == r2["text"] and r2["cached"] and j.client.calls == 1  # one live call
    j.complete("s", p + " ")  # changed prompt
    assert j.client.calls == 2  # cache miss
    k = scripted_judge("a", "fam-a", {}, cache=tmp_path / "c")  # same cache dir, new client
    k.client.model = "other-model"  # different model
    k.complete("s", p)  # call
    assert k.client.calls == 1  # model change -> miss
    k.replay_only = True  # forbid live calls
    with pytest.raises(ModelError):  # miss must fail
        k.complete("s", p + "!!")  # new prompt
