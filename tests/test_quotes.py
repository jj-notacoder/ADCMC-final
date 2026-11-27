"""Quote verification: no quote, no score."""

from pda.text import normalize, verify_quote  # module under test

from .conftest import units_of  # helper

Q32 = "Level 2 is declared when treated-water storage falls below 12 hours of demand."  # genuine sentence in Section 3.1


def test_valid_section_quote(ds):
    """A verbatim quote from the cited section verifies and keeps original wording."""
    r = verify_quote(Q32, "3.1", units_of(ds, "PLN-WTR-001", "0.9-review"))  # verify
    assert r["valid"] and r["original"] == Q32.rstrip(".")  # original span (trailing period trimmed)


def test_valid_annex_quote_and_ref_forms(ds):
    """Annex refs written as 'Annex B' and unicode m³ written as m3 both verify."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # plan units
    assert verify_quote("inventory records RES-0417 to RES-0420", "Annex B", u)["valid"]  # annex quote
    assert verify_quote("Tanker delivery: 42,000 m3 per day from day 2", "B", u)["valid"]  # NFKC: ³ -> 3


def test_fabricated_quote_rejected(ds):
    """The brief's example: 'the plant has two intakes' is not in the plan."""
    r = verify_quote("the plant has two intakes", "3.2", units_of(ds, "PLN-WTR-001", "0.9-review"))  # verify
    assert not r["valid"] and r["reason"] == "not_found"  # fabricated


def test_paraphrase_rejected(ds):
    """A paraphrase with the same meaning is still rejected."""
    r = verify_quote("Level 2 is declared when storage drops under 12 hours of demand", "3.1", units_of(ds, "PLN-WTR-001", "0.9-review"))  # paraphrase
    assert not r["valid"]  # rejected


def test_wrong_section_rejected(ds):
    """A genuine sentence cited to the wrong section is rejected (and diagnosed)."""
    r = verify_quote(Q32, "3.2", units_of(ds, "PLN-WTR-001", "0.9-review"))  # wrong ref
    assert not r["valid"] and r["reason"] == "wrong_section" and r["found_in"] == ["3.1"]  # diagnosed


def test_meaning_altered_rejected(ds):
    """Changing a number, or dropping a 'not' with an ellipsis, is rejected."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # plan units
    assert not verify_quote(Q32.replace("12", "24"), "3.1", u)["valid"]  # number changed
    toy = [{"ref": "3.2", "text": "During an intake closure, the second intake will not carry full load."}]  # synthetic unit
    assert verify_quote("the second intake will ... carry full load", "3.2", toy)["reason"] == "ellipsis_gap_rejected"  # negation skipped


def test_ellipsis_ordered_segments(ds):
    """Ordered segments of one section verify; reversed order does not."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # plan units
    assert verify_quote("Level 2 is declared when treated-water storage ... Level 3 is declared when it falls below 4 hours", "3.1", u)["valid"]  # in order
    assert not verify_quote("Level 3 is declared when it falls below 4 hours ... Level 2 is declared when treated-water storage", "3.1", u)["valid"]  # reversed


def test_short_missing_unknown_and_unseen(ds):
    """Missing, too short, unknown section and unseen section are rejected with causes."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review")  # plan units
    assert verify_quote(None, "3.1", u)["reason"] == "missing_quote"  # no quote
    assert verify_quote("Level 2", "3.1", u)["reason"] == "too_short"  # trivial quote
    assert verify_quote(Q32, "9.9", u)["reason"] == "unknown_section"  # no such section
    assert verify_quote(Q32, "3.1", u, allowed_refs={"3.2"})["reason"] == "section_not_shown"  # judge never saw 3.1


def test_arabic_quote_with_diacritics(ds):
    """An Arabic quote verifies with or without short vowels / hamza forms, but a different word does not."""
    u = units_of(ds, "PLN-WTR-001", "0.9-review", "ar")  # Arabic plan
    sec = next(x for x in u if x["ref"] == "3.2")  # Section 3.2
    q = "وأثناء إغلاق المأخذ، سيتحمل المأخذ الثاني الحمل الكامل"  # genuine Arabic sentence
    assert q in sec["text"] and verify_quote(q, "3.2", u)["valid"]  # verbatim
    voweled = "وأثناءَ إغلاقِ المأخذ، سيتحمّلُ المأخذُ الثاني الحملَ الكامل"  # same words with harakat
    assert verify_quote(voweled, "3.2", u)["valid"]  # diacritics normalised
    assert verify_quote(q.replace("إغلاق", "اغلاق"), "3.2", u)["valid"]  # hamza-below alef unified
    assert not verify_quote(q.replace("الثاني", "الثالث"), "3.2", u)["valid"]  # 'second' -> 'third' rejected


def test_normalisation_does_not_merge_ta_marbuta():
    """Ta marbuta and ha stay distinct (no meaning-changing letter merging)."""
    assert normalize("مدرسة") != normalize("مدرسه")  # different letters remain different
