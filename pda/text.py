"""Text normalisation for exact quote matching, and quote verification.

Three representations are kept apart:
  * original text  - authoritative; quotes are reported as original spans;
  * match text     - conservative normalisation used ONLY to compare a quote
                     with its cited section (built here with an offset map
                     back to the original characters);
  * retrieval text - tokens for search (see retrieval.py).

Documented normalisation for matching (nothing else is accepted):
  1. Unicode NFKC per character (e.g. superscript 3 -> 3, Arabic presentation
     forms -> base letters).
  2. Typographic quotes/apostrophes -> ASCII; Unicode dashes -> '-'.
  3. Case folding (case never changes the meaning of a plan clause here).
  4. Any run of whitespace -> one space.
  5. Arabic only: tatweel and short-vowel diacritics (harakat) removed; alef
     with hamza/madda variants -> bare alef.  Ta marbuta and alef maqsura are
     NOT merged, because that could make different words match.
Fuzzy or semantic similarity is never used as proof of quotation.

Quote policy: one contiguous passage, or ordered segments separated by an
ellipsis ('...' or U+2026) that all occur, in order, inside the SAME cited
section.  Each segment needs at least `min_words` words.
"""

import re  # whitespace and ellipsis handling
import unicodedata  # NFKC normalisation

_QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"'}  # curly/angle quotes -> ASCII
_DASHES = {c: "-" for c in "‐‑‒–—―−"}  # hyphen, non-breaking hyphen, figure dash, en/em dash, minus -> '-'
_AR_DIACRITICS = set(chr(c) for c in range(0x064B, 0x0653)) | {"ٰ", "ـ"}  # fathatan..sukun, superscript alef, tatweel
_AR_ALEF = {"آ": "ا", "أ": "ا", "إ": "ا", "ٱ": "ا"}  # alef madda / hamza above / hamza below / wasla -> alef
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")  # '...' or the single ellipsis character
_TRIM = " \t\r\n\"'.,;:()[]"  # characters stripped from the two ends of a quote (models often add them)
_GAP_FORBIDDEN = re.compile(r"\b(?:not|no|never|none|nor|without|unless|except|only|may|might|cannot|can't|won't|don't|doesn't|isn't|aren't)\b|(?:^|\s)(?:لا|لم|لن|ليس|ليست|غير|دون|بدون|إلا|الا|قد)(?:\s|$)")  # words whose omission can reverse or weaken meaning (EN + AR)
MAX_GAP_CHARS = 200  # an ellipsis may skip at most this many normalised characters, so distant passages are never joined


def normalize_with_map(text: str):
    """Return (normalised_text, index_map) where index_map[i] is the index in
    the ORIGINAL text that produced normalised character i.

    The map lets a verified quote be reported as an exact original span.
    """
    out, idx = [], []  # normalised characters and their source positions
    prev_space = True  # True at start so leading whitespace is dropped
    for i, ch in enumerate(text):  # walk the original text once
        for c in unicodedata.normalize("NFKC", ch):  # one char may expand (e.g. ligatures)
            c = _QUOTES.get(c, _DASHES.get(c, c))  # typographic quotes and dashes
            if c in _AR_DIACRITICS:  # Arabic short vowels / tatweel carry no letters
                continue  # drop them
            c = _AR_ALEF.get(c, c)  # unify alef variants
            for f in c.casefold():  # case folding may also expand (e.g. German sharp s)
                if f.isspace():  # any whitespace character
                    if prev_space:  # collapse runs of whitespace
                        continue  # skip repeated space
                    f, prev_space = " ", True  # emit a single ASCII space
                else:  # ordinary character
                    prev_space = False  # next whitespace will be emitted
                out.append(f)  # normalised character
                idx.append(i)  # where it came from
    while out and out[-1] == " ":  # drop trailing space
        out.pop()  # remove character
        idx.pop()  # and its mapping
    return "".join(out), idx  # normalised text and offset map


def normalize(text: str) -> str:
    """Normalised text only (no map)."""
    return normalize_with_map(text)[0]  # discard the map


def normalize_ref(ref) -> str:
    """Normalise a section reference a judge wrote: 'Section 3.1' -> '3.1',
    'Annex b' -> 'B', '§3.2' -> '3.2'.  Returns '' for missing input."""
    if ref is None:  # judge gave no reference
        return ""  # empty means unknown
    r = str(ref).strip()  # tolerate numbers and surrounding spaces
    r = re.sub(r"^(?:section|sec\.?|annex|appendix|§|القسم|الملحق)\s*", "", r, flags=re.IGNORECASE).strip().rstrip(".")  # drop label words
    return r.upper() if re.fullmatch(r"[A-Za-z]", r) else r  # annex letters are upper case


def verify_quote(quote, section_ref, units: list, allowed_refs=None, min_words: int = 3) -> dict:
    """Check a judge's quote against the cited section only.

    Inputs
        quote, section_ref: as returned by the judge.
        units: plan units from adapter.plan_units (original text).
        allowed_refs: refs actually shown to the judge (None = any unit).
        min_words: minimum words per quote segment.
    Output
        {"valid": bool, "reason": str, "section_ref": normalised ref,
         "spans": [(start, end), ...] original offsets, "original": str}
        Reasons: ok, missing_quote, too_short, unknown_section,
        section_not_shown, wrong_section (quote exists elsewhere), not_found,
        ellipsis_gap_rejected (skipped text too long or contains negation/modality).
    """
    ref = normalize_ref(section_ref)  # tolerate 'Section 3.1'
    res = {"valid": False, "reason": "", "section_ref": ref, "spans": [], "original": None}  # default: rejected
    if not isinstance(quote, str) or not quote.strip():  # no quote, no score
        res["reason"] = "missing_quote"  # logged by the caller
        return res  # rejected
    by_ref = {u["ref"]: u for u in units}  # ref -> unit
    if ref not in by_ref:  # cited a section the plan does not have
        res["reason"] = "unknown_section"  # e.g. hallucinated "9.9"
        return res  # rejected
    if allowed_refs is not None and ref not in allowed_refs:  # judge could not have seen this section
        res["reason"] = "section_not_shown"  # quoting unseen text is not grounded
        return res  # rejected
    segments = [s.strip(_TRIM) for s in _ELLIPSIS.split(quote.strip().strip(_TRIM))]  # split on ellipses, trim decoration
    segments = [s for s in segments if s]  # drop empty pieces (e.g. a leading ellipsis)
    if not segments or any(len(normalize(s).split()) < min_words for s in segments):  # each piece must be substantive
        res["reason"] = "too_short"  # e.g. quoting just "Level 2"
        return res  # rejected
    norm_text, imap = normalize_with_map(by_ref[ref]["text"])  # cited section, normalised with offsets
    pos, spans = 0, []  # search cursor and matched spans
    for seg in segments:  # every segment must appear, in order
        ns = normalize(seg)  # normalised segment
        k = norm_text.find(ns, pos)  # exact substring search after the previous segment
        if k < 0:  # not found in order inside the cited section
            spans = None  # mark failure
            break  # stop searching
        if spans and (k - pos > MAX_GAP_CHARS or _GAP_FORBIDDEN.search(norm_text[pos:k])):  # the skipped text is too long or could change the meaning
            res["reason"] = "ellipsis_gap_rejected"  # e.g. '... will ... carry' that drops a 'not'
            return res  # rejected
        spans.append((imap[k], imap[k + len(ns) - 1] + 1))  # map back to original [start, end)
        pos = k + len(ns)  # next segment must come later
    if spans is None:  # failed in the cited section
        elsewhere = [u["ref"] for u in units if u["ref"] != ref and all(normalize(s) in normalize(u["text"]) for s in segments)]  # diagnostic only
        res["reason"] = "wrong_section" if elsewhere else "not_found"  # distinguish citation error from fabrication
        res["found_in"] = elsewhere  # for the log; never used to accept the quote
        return res  # rejected
    original = by_ref[ref]["text"]  # authoritative text
    res.update(valid=True, reason="ok", spans=spans, original=" ... ".join(original[a:b] for a, b in spans))  # report the ORIGINAL wording
    return res  # accepted
