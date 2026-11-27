"""Deterministic checks: everything code can decide or measure, no models.

Input
    One plan (primary language), its other-language version if supplied, its
    plan-link records, and the inventory / facility / sub-asset / score
    records from the Dataset.  `evaluation_time` is pinned by configuration.
Output
    A `facts` dict:
      found_fails           automatic fails decided by code (rubric-defined only)
      caps                  {criterion: (max score, reason)} implied by anchors
      deterministic_scores  {criterion: {...}} scored without a model call
      facility_flags        plan_link claims that contradict a record
      facility_claims       every claim with its comparison status
      review_flags          things a reviewer should look at (not failures)
      plus the raw facts shown to judges (inventory, facilities, bilingual ...)
Assumptions (see DECISIONS.md)
    C8 range citations, C9 null owner, 5.1 scoring note (found fail only for a
    cited ID that does not exist), 10.4 scoring note (one language -> 0).
Failure behaviour
    Missing or null records produce explicit 'unknown'/'missing' statuses;
    they are never treated as a contradiction or as zero.
"""

import re  # citation and number patterns
from datetime import date, datetime  # expiry and verification dates
from fractions import Fraction  # exact quantity arithmetic

from .text import normalize  # same conservative normalisation as quote matching

RES_ID = re.compile(r"\bRES-(\d{4})\b")  # an inventory record ID, e.g. RES-0417
RES_RANGE = re.compile(r"\bRES-(\d{4})\s*(?:to|through|until|-|–|—|إلى|الى|حتى)\s*(?:RES-)?(\d{4})\b")  # 'RES-0417 to RES-0420'; Arabic 'ila'/'hatta' also accepted
CLAIM_FIELD = re.compile(r"^(sub_asset|facility):([A-Z0-9-]+)\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)$")  # mirrors the plan_link schema pattern
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٬٫", "01234567890123456789,.")  # Arabic-Indic and Persian digits, Arabic thousands/decimal separators
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")  # 1,000,000 or 42.5 or 46
_EN_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}  # small English number words
_AR_WORDS = {"واحد": 1, "واحدة": 1, "اثنان": 2, "اثنين": 2, "ثلاث": 3, "ثلاثة": 3, "أربع": 4, "أربعة": 4, "خمس": 5, "خمسة": 5, "ست": 6, "ستة": 6, "سبع": 7, "سبعة": 7, "ثماني": 8, "ثمانية": 8, "تسع": 9, "تسعة": 9, "عشر": 10, "عشرة": 10}  # common Arabic cardinal forms 1-10
_SENT = re.compile(r"(?<!\bNo\.)(?<!\bArt\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?؟])\s+")  # sentence break after . ! ? or Arabic question mark, except after common abbreviations


def sentences(text: str) -> list:
    """Split text into sentences, keeping 'Regulation No. 4' in one piece."""
    return [s for s in _SENT.split(text) if s.strip()]  # drop empty pieces


def numbers_in(text: str) -> set:
    """Canonical numbers written with digits (Arabic digits converted), as Fractions."""
    t = text.translate(_AR_DIGITS)  # unify digit forms in a separate numeric layer only
    return {Fraction(m.replace(",", "")) for m in NUMBER.findall(t)}  # remove thousands separators


def number_words_in(text: str) -> set:
    """Numbers written as words (English 0-12, Arabic 1-10), as Fractions."""
    toks = re.findall(r"\w+", normalize(text))  # normalised word tokens
    return {Fraction(_EN_WORDS[t]) for t in toks if t in _EN_WORDS} | {Fraction(_AR_WORDS[t]) for t in toks if t in _AR_WORDS}  # union of both languages


def _num(x):
    """Exact Fraction for an int/float (bool excluded), else None."""
    return Fraction(str(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) else None  # str() avoids float artefacts


def values_equal(a, b) -> bool:
    """Type-aware equality: numbers numerically (2 == 2.0), booleans and others strictly."""
    na, nb = _num(a), _num(b)  # numeric views (None for non-numbers)
    if na is not None and nb is not None:  # both numeric
        return na == nb  # exact numeric comparison
    if isinstance(a, bool) or isinstance(b, bool):  # never let True equal 1
        return type(a) is type(b) and a == b  # both must be booleans
    return a == b  # strings, None, lists


def resolve_claim(field: str, dataset):
    """Resolve 'sub_asset:SA-X.units' or 'facility:AST-0001.continuity.buffer_hours'.

    Returns (status, record_value, record_asset_id) where status is one of
    'ok', 'bad_path', 'record_missing', 'field_missing'.  No eval is used.
    """
    m = CLAIM_FIELD.match(field or "")  # parse the path
    if not m:  # malformed path
        return "bad_path", None, None  # cannot compare
    kind, rid, path = m.groups()  # e.g. ('sub_asset', 'SA-INTAKE', 'units')
    rec = (dataset.sub_assets if kind == "sub_asset" else dataset.facilities).get(rid)  # look up the record
    if rec is None:  # no such record: unknown, not a contradiction
        return "record_missing", None, None  # reviewer must check
    cur = rec  # walk the dotted path through nested objects
    for part in path.split("."):  # e.g. continuity -> buffer_hours
        if not isinstance(cur, dict) or part not in cur:  # field absent from the record
            return "field_missing", None, rec.get("asset_id")  # unknown
        cur = cur[part]  # descend
    return "ok", cur, rec.get("asset_id")  # value may legitimately be None (unknown)


def facility_check(links: list, dataset, proposals=()) -> tuple:
    """Compare every claim in authoritative plan links with the records.

    Authoritative = pack plan_link records + proposals that carry a non-empty
    'confirmed_by'.  Unconfirmed proposals are compared too, but only produce
    review suggestions, never facility flags (TB: a person must confirm).
    Returns (facility_flags, claim_results, review_suggestions).
    """
    confirmed = [p for p in proposals if isinstance(p.get("confirmed_by"), str) and p["confirmed_by"].strip()]  # human-confirmed proposals only
    unconfirmed = [p for p in proposals if p not in confirmed]  # everything else stays a suggestion
    flags, results, suggestions = [], [], []  # outputs
    for source, group in (("plan_link", list(links) + confirmed), ("proposal", unconfirmed)):  # authoritative first
        for l in group:  # each link
            claim = l.get("claim")  # may be null (reliance without a checkable claim)
            if not claim:  # nothing to compare
                continue  # skip
            status, rv, rec_asset = resolve_claim(claim["field"], dataset)  # look up the record value
            if status == "ok" and rv is None:  # record exists but value unknown
                status = "record_value_unknown"  # null is unknown, never a mismatch
            elif status == "ok":  # comparable
                status = "match" if values_equal(claim["value"], rv) else "mismatch"  # code compares, never a model
            res = {"section_ref": l["section_ref"], "asset_id": l["asset_id"], "claim": claim, "record_value": rv, "status": status, "source": source}  # full result
            if rec_asset and rec_asset != l["asset_id"]:  # path points at another facility's record
                res["warning"] = f"claim path belongs to {rec_asset}, link names {l['asset_id']}"  # reviewer note
            results.append(res)  # keep every comparison
            if status == "mismatch" and source == "plan_link":  # contradiction in an authoritative link
                flags.append({"section_ref": l["section_ref"], "asset_id": l["asset_id"], "claim": {"field": claim["field"], "value": claim["value"]}, "record_value": rv})  # schema fields only
            elif status == "mismatch":  # contradiction in an unconfirmed proposal
                suggestions.append(res)  # needs human confirmation before it can count
    return flags, results, suggestions  # flags drive the verdict cap


def inventory_citations(units: list, dataset) -> list:
    """Every inventory citation with its section, IDs, range flag and existence.

    A range 'RES-0417 to RES-0420' cites its endpoints explicitly; interior IDs
    are listed separately (C8).
    """
    out = []  # one entry per citation
    for u in units:  # every section and annex
        text = u["text"].translate(_AR_DIGITS)  # Arabic digits in IDs, just in case
        covered = []  # character ranges already explained by a range citation
        for m in RES_RANGE.finditer(text):  # ranges first
            a, b = int(m.group(1)), int(m.group(2))  # numeric endpoints
            lo, hi = min(a, b), max(a, b)  # tolerate reversed order
            ends = [f"RES-{lo:04d}", f"RES-{hi:04d}"]  # explicit endpoints
            interior = [f"RES-{i:04d}" for i in range(lo + 1, hi)] if hi - lo <= 50 else []  # implied IDs (bounded to avoid absurd ranges)
            out.append({"ref": u["ref"], "ids": ends, "interior": interior, "range": True, "missing": [i for i in ends if i not in dataset.inventory], "interior_missing": [i for i in interior if i not in dataset.inventory]})  # existence check
            covered.append(m.span())  # remember the span
        for m in RES_ID.finditer(text):  # single IDs
            if any(s <= m.start() < e for s, e in covered):  # part of a range already handled
                continue  # skip
            rid = m.group(0)  # e.g. RES-0489
            out.append({"ref": u["ref"], "ids": [rid], "interior": [], "range": False, "missing": [] if rid in dataset.inventory else [rid], "interior_missing": []})  # existence check
    return out  # list of citations


def inventory_sentence_facts(units: list, dataset, evaluation_time: datetime) -> list:
    """For each sentence that cites inventory: totals by unit from the cited
    records, readiness, verification age, and numbers the sentence claims in
    the same unit.  'possible_overstatement' when every claimed number in a
    record unit exceeds the cited records' total.
    """
    facts = []  # one per citing sentence
    for u in units:  # every unit
        for s in sentences(u["text"]):  # every sentence
            cits = inventory_citations([{"ref": u["ref"], "text": s}], dataset)  # citations in this sentence only
            if not cits:  # nothing cited
                continue  # skip
            ids = sorted({i for c in cits for i in c["ids"] + c["interior"] if i in dataset.inventory})  # existing cited records
            totals = {}  # unit -> exact total (None when any quantity is unknown)
            for rid in ids:  # sum by unit
                rec = dataset.inventory[rid]  # record
                q = _num(rec["quantity"])  # None means unknown, never zero
                prev = totals.get(rec["unit"], Fraction(0))  # running total
                totals[rec["unit"]] = None if (q is None or prev is None) else prev + q  # unknown poisons the sum
            flat = normalize(s).translate(_AR_DIGITS)  # normalised sentence (m³ -> m3)
            claimed = {}  # unit -> claimed numbers in that unit
            for unit in totals:  # look for numbers followed by the unit's root word
                root = re.escape(normalize(unit).split("/")[0].strip().rstrip("s"))  # 'm3/day' -> 'm3', 'litre' -> 'litre'
                claimed[unit] = [float(Fraction(n.replace(",", ""))) for n in re.findall(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*" + root, flat)]  # e.g. '42,000 m3'
            over = [unit for unit, nums in claimed.items() if nums and totals[unit] is not None and all(Fraction(str(n)) > totals[unit] for n in nums)]  # all claims exceed the records
            stale = [rid for rid in ids if dataset.inventory[rid]["last_verified"] and (evaluation_time.date() - date.fromisoformat(dataset.inventory[rid]["last_verified"])).days > 183]  # older than ~6 months (5.2 anchor 4)
            facts.append({"ref": u["ref"], "sentence": s, "records": ids, "totals_by_unit": {k: (float(v) if v is not None else None) for k, v in totals.items()}, "claimed_by_unit": claimed, "possible_overstatement": over, "not_ready_or_limited": [rid for rid in ids if dataset.inventory[rid]["readiness"] in ("limited", "not_ready")], "verified_over_6_months_ago": stale})  # all facts
    return facts  # list


def relied_on_facilities(links: list, units: list, dataset, evaluation_time: datetime) -> list:
    """For every facility a plan_link says the plan relies on: is it named in
    the plan text (by asset ID or full English/Arabic name), and what is its
    current score record?  Score states: current, missing, future_dated."""
    full = normalize(" ".join(u["text"] for u in units))  # whole plan, normalised
    out = []  # one entry per relied-on asset
    for aid in sorted({l["asset_id"] for l in links}):  # unique assets, stable order
        fac = dataset.facilities.get(aid)  # facility record (may be missing)
        names = [n for n in ([fac.get("name_en"), fac.get("name_ar")] if fac else []) if n]  # names to look for
        named = normalize(aid) in full or any(normalize(n) in full for n in names)  # ID or exact full name present
        hist = [r for r in dataset.scores.get(aid, []) if datetime.fromisoformat(r["computed_at"]) <= evaluation_time]  # scores known at evaluation time
        future = [r for r in dataset.scores.get(aid, []) if datetime.fromisoformat(r["computed_at"]) > evaluation_time]  # records after the pinned time
        rec = hist[-1] if hist else None  # latest score at evaluation time
        state = "current" if rec else ("future_dated" if future else "missing")  # never infer a value from absence
        out.append({"asset_id": aid, "name_en": fac.get("name_en") if fac else None, "facility_record": bool(fac), "named_in_plan": named, "reliance": sorted({l["reliance"] for l in links if l["asset_id"] == aid}), "score_state": state, "score": rec["score"] if rec else None, "band": rec["band"] if rec else None, "score_computed_at": rec["computed_at"] if rec else None})  # facts for 8.4
    return out  # list


def bilingual_check(primary_units: list, other_units) -> dict:
    """Compare numbers between language versions section by section (10.4).

    A number counts as different only if it is written with digits in one
    version and appears neither as digits nor as a number word in the same
    section of the other version.  Returns status 'single_language',
    'refs_differ', 'numbers_agree' or 'numbers_differ' with the differences.
    """
    if other_units is None:  # only one language supplied
        return {"status": "single_language", "differences": []}  # 10.4 scoring note -> 0
    a = {u["ref"]: u["text"] for u in primary_units}  # primary language by ref
    b = {u["ref"]: u["text"] for u in other_units}  # other language by ref
    if set(a) != set(b):  # structure itself differs
        return {"status": "refs_differ", "differences": [{"only_primary": sorted(set(a) - set(b)), "only_other": sorted(set(b) - set(a))}]}  # reviewer must look
    diffs = []  # per-section differences
    for ref in a:  # aligned sections
        na, nb = numbers_in(a[ref]), numbers_in(b[ref])  # digit numbers
        wa, wb = na | number_words_in(a[ref]), nb | number_words_in(b[ref])  # digits plus number words
        only_a, only_b = sorted(na - wb), sorted(nb - wa)  # one-sided digit numbers
        if only_a or only_b:  # genuine numeric disagreement
            diffs.append({"ref": ref, "only_primary": [float(x) for x in only_a], "only_other": [float(x) for x in only_b]})  # record it
    return {"status": "numbers_differ" if diffs else "numbers_agree", "differences": diffs}  # summary


OUTSIDE_HELP = re.compile(r"mutual[- ]aid|neighbou?ring (?:\w+ )?(?:authorit|utilit|emirate|hospital|health)|supplier|contractor|contracted|private (?:\w+ )?compan|under (?:\w+ ){0,3}(?:agreement|arrangement|contract)|\bhire[sd]?\b|مساعدة متبادلة|مورد|مقاول|بموجب (?:\S+ ){0,3}(?:اتفاقية|عقد|ترتيب)", re.I)  # outside-help signals (EN + AR); generic words such as 'Company' alone are deliberately excluded
AGREEMENT_REF = re.compile(r"\b(?!RES-|AST-|PLN-|RSK-|SA-)[A-Z]{2,5}(?:-[A-Z0-9]{1,6}){2,4}\b")  # agreement-style reference such as SUP-WU-2024-11 or MAA-WU-2023-02 (inventory, asset, plan, risk and sub-asset IDs excluded)


def outside_help_sentences(units: list) -> list:
    """Sentences that mention outside help, and whether each carries an agreement reference (9.2 fact)."""
    out = []  # one entry per matching sentence
    for u in units:  # every unit
        for s in (c.strip() for sent in sentences(u["text"]) for c in re.split(r";|؛", sent)):  # every clause (';' or Arabic semicolon) so one listed agreement cannot cover a neighbouring clause
            if OUTSIDE_HELP.search(s):  # mentions mutual aid / suppliers / contractors
                out.append({"ref": u["ref"], "sentence": s, "agreement_refs": AGREEMENT_REF.findall(s)})  # with any agreement IDs found
    return out  # list


def layout_check(plan: dict) -> dict:
    """Which top-level sections 1-8 and annexes A-D (TB plan layout) are present."""
    tops = {s["section_ref"].split(".")[0] for s in plan["sections"]}  # '3.2' -> '3'
    annexes = {a["annex_ref"] for a in plan["annexes"]}  # e.g. {'A','B','C'}
    return {"missing_sections": [str(i) for i in range(1, 9) if str(i) not in tops], "missing_annexes": [x for x in "ABCD" if x not in annexes]}  # absent parts


def run_checks(plan: dict, units: list, other_units, links: list, dataset, evaluation_time: datetime, proposals=()) -> dict:
    """Run every deterministic check and derive fails, caps and code scores."""
    facts = {"review_flags": [], "found_fails": [], "caps": {}, "deterministic_scores": {}}  # outputs filled below
    if plan["owner"] is None:  # schema: null means none is named (C9)
        facts["found_fails"].append({"criterion": "10.1", "reason": "No named owner: the plan's owner field is null.", "source": "code"})  # rubric 10.1 auto-fail text
        facts["deterministic_scores"]["10.1"] = {"score": 0, "reason": "Owner field is null (no owner named).", "evidence": {"owner": None}}  # anchor 0: no owner
    if plan["expiry"] is None:  # no expiry date
        facts["found_fails"].append({"criterion": "10.2", "reason": "No expiry date: the plan's expiry field is null.", "source": "code"})  # rubric 10.2 auto-fail text
        facts["caps"]["10.2"] = (1, "expiry field is null; anchors 2-4 require an expiry date")  # cannot exceed 1
    elif date.fromisoformat(plan["expiry"]) < evaluation_time.date():  # an expired date is NOT the rubric's 'no expiry'
        facts["review_flags"].append(f"plan_expired_{plan['expiry']}")  # reviewer attention only
    facts["layout"] = layout_check(plan)  # structural completeness
    facts["outside_help"] = outside_help_sentences(units)  # 9.2 fact (judges decide reliance and adequacy)
    if facts["layout"]["missing_sections"] or facts["layout"]["missing_annexes"]:  # incomplete layout
        facts["review_flags"].append("layout_incomplete")  # reviewer attention
    cits = inventory_citations(units, dataset)  # every inventory citation
    facts["inventory_citations"] = cits  # shown to 5.x judges
    missing = sorted({i for c in cits for i in c["missing"]})  # cited IDs (singles/endpoints) that do not exist
    if missing:  # 5.1 scoring note: found fail only for a cited ID that does not exist
        facts["found_fails"].append({"criterion": "5.1", "reason": f"Cites inventory record(s) {', '.join(missing)} that no inventory record holds.", "source": "code"})  # found fail
        facts["caps"]["5.1"] = (3, "a cited inventory record does not exist; anchor 4 requires every cited record to exist")  # cap
    if any(c["interior_missing"] for c in cits):  # a range implies IDs that do not exist
        facts["review_flags"].append("inventory_range_has_missing_interior_ids")  # reviewer attention (C8)
    facts["inventory_sentences"] = inventory_sentence_facts(units, dataset, evaluation_time)  # sums, readiness, staleness
    if any(f["possible_overstatement"] for f in facts["inventory_sentences"]):  # claimed quantity above the records
        facts["review_flags"].append("inventory_quantity_overstated")  # relevant to 5.2/5.3
    flags, claims, suggestions = facility_check(links, dataset, proposals)  # facility claims vs records
    facts["facility_flags"], facts["facility_claims"], facts["link_suggestions"] = flags, claims, suggestions  # store all three
    for c in claims:  # non-mismatch problems are review items, not flags
        if c["status"] in ("record_missing", "field_missing", "bad_path", "record_value_unknown"):  # cannot verify
            facts["review_flags"].append(f"facility_claim_unverifiable_{c['section_ref']}_{c['status']}")  # reviewer attention
    rel = relied_on_facilities(links, units, dataset, evaluation_time)  # 8.4 facts
    facts["relied_on_facilities"] = rel  # shown to 8.3/8.4 judges
    unnamed = [r["asset_id"] for r in rel if not r["named_in_plan"]]  # relied on but never named
    if unnamed:  # rubric 8.4 auto-fail: a relied-on facility unnamed
        facts["found_fails"].append({"criterion": "8.4", "reason": f"Relied-on facility not named in the plan: {', '.join(unnamed)}.", "source": "code"})  # found fail
        facts["caps"]["8.4"] = (0 if len(unnamed) == len(rel) else 1, "relied-on facilities unnamed; anchor 2+ requires every one named")  # anchors 0/1
    if any(r["score_state"] != "current" for r in rel):  # missing or future-dated score record
        facts["review_flags"].append("relied_on_facility_score_record_not_current")  # reviewer attention
    bi = bilingual_check(units, other_units)  # 10.4
    facts["bilingual"] = bi  # shown to the 10.4 judges when numbers agree
    if bi["status"] == "single_language":  # scoring note 10.4
        facts["deterministic_scores"]["10.4"] = {"score": 0, "reason": "Only one language version is supplied (rubric scoring note 10.4).", "evidence": bi}  # anchor 0
    elif bi["status"] == "numbers_differ":  # anchor 1: versions differ in numbers
        facts["deterministic_scores"]["10.4"] = {"score": 1, "reason": "The two language versions give different numbers in: " + ", ".join(d["ref"] for d in bi["differences"]) + ".", "evidence": bi}  # anchor 1
        facts["review_flags"].append("bilingual_numbers_differ")  # reviewer attention
    elif bi["status"] == "refs_differ":  # cannot align sections
        facts["review_flags"].append("bilingual_sections_differ")  # judges still score; reviewer checks
    return facts  # everything code knows
