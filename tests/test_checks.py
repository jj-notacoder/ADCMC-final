"""Deterministic checks: facility claims, inventory, bilingual numbers, plan fields."""

import copy  # modify plans safely

from pda.checks import facility_check, inventory_citations, resolve_claim, run_checks, values_equal  # module under test

from .conftest import T_EVAL, units_of  # helpers


def _facts(ds, pid, v, both=True, plan=None):
    """Run checks on a plan version (optionally a modified plan dict)."""
    langs = ds.plans[(pid, v)]  # language versions
    p = plan or langs["en"]["plan"]  # primary plan
    from pda.adapter import plan_units  # local import keeps the helper short
    other = plan_units(langs["ar"]["plan"]) if both and "ar" in langs else None  # other language
    return run_checks(p, plan_units(p), other, ds.links_for(pid, v), ds, T_EVAL)  # checks


def test_claim_path_resolution(ds):
    """Paths resolve through records without eval; missing/unknown are distinct states."""
    assert resolve_claim("sub_asset:SA-INTAKE.units", ds) == ("ok", 1, "AST-0001")  # one intake
    assert resolve_claim("facility:AST-0001.continuity.buffer_hours", ds) == ("ok", 24, "AST-0001")  # nested field
    assert resolve_claim("sub_asset:SA-NOPE.units", ds)[0] == "record_missing"  # unknown record
    assert resolve_claim("facility:AST-0001.continuity.nope", ds)[0] == "field_missing"  # unknown field
    assert resolve_claim("__import__('os').system('x')", ds)[0] == "bad_path"  # never evaluated


def test_values_equal_types():
    """Numbers compare numerically; booleans never equal integers; null is not zero."""
    assert values_equal(2, 2.0) and not values_equal(2, 1)  # numeric
    assert not values_equal(True, 1) and not values_equal(None, 0)  # strict types


def test_water_plan_facility_flag(ds):
    """Section 3.2 claims 2 intakes; the record says 1 -> one flag; true claims pass."""
    f = _facts(ds, "PLN-WTR-001", "0.9-review")  # checks
    assert f["facility_flags"] == [{"section_ref": "3.2", "asset_id": "AST-0001", "claim": {"field": "sub_asset:SA-INTAKE.units", "value": 2}, "record_value": 1}]  # the only flag
    assert sorted(c["status"] for c in f["facility_claims"]) == ["match", "match", "mismatch"]  # 5 RO trains and 24 h buffer are true


def test_null_record_value_is_unknown_not_mismatch(ds):
    """A claim against a null record value is unknown, never a flag."""
    link = {"plan_id": "PLN-X-001", "plan_version": "1", "section_ref": "1.1", "asset_id": "AST-0002", "assumption": None, "claim": {"field": "facility:AST-0002.continuity.buffer_hours", "value": 0}, "reliance": "high"}  # Substation A buffer is null in the record
    flags, res, _ = facility_check([link], ds)  # compare
    assert flags == [] and res[0]["status"] == "record_value_unknown"  # unknown, not contradiction


def test_unconfirmed_proposal_never_flags(ds):
    """A model-proposed link that contradicts a record stays a suggestion until confirmed."""
    prop = {"plan_id": "PLN-WTR-001", "plan_version": "0.9-review", "section_ref": "3.3", "asset_id": "AST-0001", "assumption": "x", "claim": {"field": "sub_asset:SA-RO.units", "value": 7}, "reliance": "high"}  # wrong claim
    flags, _, sugg = facility_check([], ds, [prop])  # unconfirmed
    assert flags == [] and len(sugg) == 1  # suggestion only
    flags, _, sugg = facility_check([], ds, [{**prop, "confirmed_by": "Planning Officer"}])  # confirmed by a person
    assert len(flags) == 1 and sugg == []  # now authoritative


def test_defect_d09_flag(ds):
    """D09: 6 RO trains claimed, record says 5 -> flag."""
    f = _facts(ds, "PLN-HEAT-002", "1.2-D09", both=False)  # checks
    assert [(x["claim"]["value"], x["record_value"]) for x in f["facility_flags"]] == [(6, 5)]  # flag


def test_defect_d03_expiry_and_d04_inventory(ds):
    """D03 null expiry -> 10.2 found fail; D04 cites RES-0489 -> 5.1 found fail."""
    f3 = _facts(ds, "PLN-HEAT-002", "1.2-D03", both=False)  # D03
    assert [x["criterion"] for x in f3["found_fails"]] == ["10.2"] and f3["caps"]["10.2"][0] == 1  # fail + cap
    f4 = _facts(ds, "PLN-HEAT-002", "1.2-D04", both=False)  # D04
    assert [x["criterion"] for x in f4["found_fails"]] == ["5.1"] and "RES-0489" in f4["found_fails"][0]["reason"]  # missing ID named


def test_baseline_has_no_code_fails(ds):
    """The Pass baseline HEAT-002 and the worked example have no code-found fails."""
    assert _facts(ds, "PLN-HEAT-002", "1.2")["found_fails"] == []  # baseline clean
    assert _facts(ds, "PLN-WTR-001", "0.9-review")["found_fails"] == []  # worked example clean


def test_inventory_range_and_sums(ds):
    """RES-0417 to RES-0420 is a range of existing records summing to 31,500 m3/day (< 42,000 claimed)."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # units
    rng = [c for c in inventory_citations(u, ds) if c["range"]]  # range citations
    assert rng[0]["ids"] == ["RES-0417", "RES-0420"] and rng[0]["missing"] == [] and rng[0]["interior"] == ["RES-0418", "RES-0419"]  # parsed
    f = _facts(ds, "PLN-WTR-001", "0.9-review")  # checks
    tanker = next(s for s in f["inventory_sentences"] if "RES-0417" in s["records"])  # tanker sentence
    assert tanker["totals_by_unit"] == {"m3/day": 31500.0} and tanker["possible_overstatement"] == ["m3/day"]  # code arithmetic
    assert "RES-0420" in tanker["not_ready_or_limited"]  # limited readiness surfaced


def test_null_quantity_is_unknown(ds):
    """A null inventory quantity makes the total unknown, never zero."""
    from pda.checks import inventory_sentence_facts  # function under test
    ds2 = copy.copy(ds)  # shallow copy of the dataset
    ds2.inventory = {**ds.inventory, "RES-0417": {**ds.inventory["RES-0417"], "quantity": None}}  # unknown quantity
    f = inventory_sentence_facts([{"ref": "B", "text": "Tankers: RES-0417 to RES-0420 give 42,000 m3 per day."}], ds2, T_EVAL)  # facts
    assert f[0]["totals_by_unit"] == {"m3/day": None} and f[0]["possible_overstatement"] == []  # no comparison on unknown


def test_outside_help_fact(ds):
    """D07: the mutual-aid sentence has no agreement reference; the baseline's does."""
    def mutual(v):
        """Outside-help sentences mentioning mutual aid for one HEAT-002 version."""
        return [o for o in _facts(ds, "PLN-HEAT-002", v, both=False)["outside_help"] if "mutual" in o["sentence"].lower()]  # filter
    assert mutual("1.2") and all(o["agreement_refs"] for o in mutual("1.2"))  # baseline: referenced
    assert any(not o["agreement_refs"] for o in mutual("1.2-D07"))  # defect: reference removed


def test_bilingual_numbers(ds):
    """Clean pair agrees; D10 Arabic numbers differ -> 10.4 = 1; one language -> 0."""
    assert _facts(ds, "PLN-HEAT-002", "1.2")["bilingual"]["status"] == "numbers_agree"  # clean
    f10 = _facts(ds, "PLN-HEAT-002", "1.2-D10")  # D10
    assert f10["deterministic_scores"]["10.4"]["score"] == 1  # anchor 1
    assert {d["ref"] for d in f10["bilingual"]["differences"]} == {"3.1", "B"}  # where they differ
    assert _facts(ds, "PLN-HEAT-002", "1.2-D01", both=False)["deterministic_scores"]["10.4"]["score"] == 0  # one language


def test_null_owner_fails_and_relied_on_naming(ds):
    """Null owner -> 10.1 fail with score 0; an unnamed relied-on facility -> 8.4 fail."""
    plan = copy.deepcopy(ds.plans[("PLN-WTR-001", "0.9-review")]["en"]["plan"])  # copy
    plan["owner"] = None  # no owner
    for s in plan["sections"] + plan["annexes"]:  # remove every mention of Substation B
        s["text"] = s["text"].replace("AST-0003", "").replace("Substation B", "the second substation")  # unnamed
    f = _facts(ds, "PLN-WTR-001", "0.9-review", plan=plan)  # checks
    crits = sorted(x["criterion"] for x in f["found_fails"])  # failed criteria
    assert crits == ["10.1", "8.4"] and f["deterministic_scores"]["10.1"]["score"] == 0 and f["caps"]["8.4"][0] == 1  # fails + caps
