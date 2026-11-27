"""Mapping step: find the plan sections relevant to each criterion.

Input
    Plan units (sections + annexes, original text), the rubric criterion,
    the per-criterion search terms (config/criterion_terms.json), the plan
    language and retrieval settings.
Output
    {"absent": bool, "refs": [unit refs in document order], "searches": [...]}.
    `searches` records what was tried, so a deterministic 0 is traceable.
Method
    * Absence test (TB step 2): broad substring search of every term in
      headings + text of ALL units.  No hit anywhere -> absent -> score 0
      without a model call.  Low similarity alone is never proof of absence.
    * Ranking: Okapi BM25 over unit heading (counted twice) + text, with a
      query built from the criterion text, all its anchors (in the plan's
      language) and its search terms.
    * Modes: "full" (every unit), "bm25" (top_k units) and "bm25_bidir"
      (top_k from a forward ranking plus top_back from the second half of the
      document, so late annexes and buried qualifications get a place).
      Selected units are always returned in original document order; the text
      itself is never reordered.
Failure behaviour
    Pure functions; unknown criterion terms fall back to rubric text only.
"""

import math  # BM25 idf and length normalisation
import re  # tokenisation
from collections import Counter  # term frequencies

from .text import normalize  # same normalisation family as quote matching

_STOP = set("a an the of and or to in on for by with as at is are be been was were this that these those it its from each every any all their they them which who whom when not".split())  # query-side stop words only; text is never stripped
_STOP_AR = {"في", "من", "على", "إلى", "عن", "أو", "و", "ثم", "التي", "الذي", "هذه", "هذا", "كل", "مع"}  # common Arabic function words


def tokens(text: str) -> list:
    """Lower-cased word/number tokens with a light English suffix strip.

    Retrieval only: 'declared'/'declares' -> 'declar'.  Negations and
    modality words are kept in the TEXT; this does not affect quoting.
    """
    out = []  # tokens
    for t in re.findall(r"[\w+\-]+", normalize(text)):  # keeps H+1, RES-0417 together
        if len(t) > 5 and t.isascii():  # only longer English words get stripped
            t = re.sub(r"(ations?|ing|ed|es|s)$", "", t)  # crude, deterministic stemming
        out.append(t)  # keep
    return out  # list of tokens


def bm25_scores(query: list, docs: list, k1: float = 1.2, b: float = 0.75) -> list:
    """Okapi BM25 score of every doc (list of tokens) for the query tokens."""
    n = len(docs)  # number of units
    avg = sum(len(d) for d in docs) / max(n, 1)  # average unit length
    df = Counter(t for d in docs for t in set(d))  # document frequency per term
    scores = []  # one score per doc
    for d in docs:  # score each unit
        tf = Counter(d)  # term counts in this unit
        s = 0.0  # running score
        for q in set(query):  # unique query terms
            if tf[q] == 0:  # term absent from this unit
                continue  # contributes nothing
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))  # BM25+ style idf (never negative)
            s += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(d) / max(avg, 1e-9)))  # saturating tf with length normalisation
        scores.append(s)  # store
    return scores  # same order as docs


def criterion_query(criterion: dict, terms: dict, lang: str) -> list:
    """Query tokens from the criterion's own words, all anchors and its terms."""
    key = "ar" if lang == "ar" else "en"  # rubric fields are *_en / *_ar
    parts = [criterion[f"text_{key}"]] + [criterion["anchors"][s][key] for s in "01234"] + terms.get(key, [])  # rubric text + anchors + search terms
    stop = _STOP_AR if lang == "ar" else _STOP  # language-specific stop words
    return [t for t in tokens(" ".join(parts)) if t not in stop and len(t) > 1]  # drop function words and single letters


def find_absent(units: list, terms: dict, lang: str) -> tuple:
    """Broad fallback search: (absent?, list of (term, refs) that matched)."""
    key = "ar" if lang == "ar" else "en"  # which term list
    hay = {u["ref"]: normalize(u["heading"] + " " + u["text"]) for u in units}  # heading + text per unit
    hits = []  # matched terms and where
    for term in terms.get(key, []):  # every configured term
        nt = normalize(term)  # same normalisation as the text
        refs = [r for r, h in hay.items() if nt in h]  # units containing the term
        if refs:  # found somewhere
            hits.append((term, refs))  # record evidence of presence
    return (not hits, hits) if terms.get(key) else (False, [])  # with no terms configured, never declare absence


def map_criterion(criterion: dict, units: list, terms: dict, lang: str, mode: str = "bm25", top_k: int = 6, top_back: int = 2) -> dict:
    """Mapping result for one criterion (see module docstring)."""
    absent, hits = find_absent(units, terms, lang)  # broad presence test first
    searches = [{"type": "term_substring", "terms": terms.get("ar" if lang == "ar" else "en", []), "hits": [{"term": t, "refs": r} for t, r in hits]}]  # provenance of the search
    if absent:  # nothing to point at anywhere in the plan
        return {"absent": True, "refs": [], "searches": searches}  # deterministic 0 downstream
    if mode == "full":  # every unit goes to the judge
        return {"absent": False, "refs": [u["ref"] for u in units], "searches": searches + [{"type": "full"}]}  # document order already
    q = criterion_query(criterion, terms, lang)  # query tokens
    docs = [tokens(u["heading"]) * 2 + tokens(u["text"]) for u in units]  # heading counted twice
    sc = bm25_scores(q, docs)  # forward ranking over the whole document
    order = sorted(range(len(units)), key=lambda i: (-sc[i], i))  # ties broken by document position (deterministic)
    chosen = [i for i in order[:top_k] if sc[i] > 0]  # best units with any overlap
    if mode == "bm25_bidir":  # backward pass: rank the second half separately
        half = len(units) // 2  # index where the later half starts
        back = sorted(range(half, len(units)), key=lambda i: (-sc[i], -i))  # later units, ties to the LATER unit
        chosen += [i for i in back[:top_back] if sc[i] > 0 and i not in chosen]  # add late evidence not already chosen
    if not chosen:  # terms present but no BM25 overlap (rare): fall back to term hits
        chosen = sorted({next(i for i, u in enumerate(units) if u["ref"] == r) for _, refs in hits for r in refs})[:top_k]  # units with substring hits
    refs = [units[i]["ref"] for i in sorted(chosen)]  # original document order
    return {"absent": False, "refs": refs, "searches": searches + [{"type": mode, "top_k": top_k, "top_back": top_back if mode == "bm25_bidir" else 0, "ranked": [[units[i]["ref"], round(sc[i], 3)] for i in order[:top_k]]}]}  # provenance
