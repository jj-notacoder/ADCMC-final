"""Criterion-specific evidence features for the CPU engine (no labels used).

Input
    A `PlanEvidence` (pda.evidence), the rubric criterion, its facet spec
    (config/criterion_facets.json), its search terms
    (config/criterion_terms.json) and the deterministic check facts.
Output
    `criterion_row(...)` -> {"features": {name: float}, "text": region text,
    "evidence": best supporting sentence (original span) or None,
    "region": provenance of the sentences used, "rule_level": 0..4}.
Feature groups (names are prefixed so ablations can drop a group)
    fac_*   facet coverage of the anchor-3 'core' and anchor-4 'plus'
            elements: anywhere in the region, in assertive sentences only,
            co-located in one sentence, in a 3-sentence window; hedge,
            negation and anchor-1 wording rates.
    anc_*   similarity of the region's sentences to each of the criterion's
            five anchors (TF-IDF fitted on the fixed rubric text only, so it
            is identical in every fold) and the gaps between anchor matches.
    pln_*   plan-level statistics shared by all criteria.
    chk_*   deterministic check facts relevant to this criterion.
    rule_level  the transparent facet scorer's level (baseline A).
No expert score, verdict, defect ID, file name, gold-directory membership or
approval status enters any feature; plan IDs are only join keys.
Regions
    'heading' units whose heading matches the spec, else BM25 top units,
              plus one hop of cross-references ("see Annex B");
    'heading_noxref' the same without cross-reference expansion;
    'full'    every sentence of the plan.
    'heading_elig' (cpu-0.7) 'heading' plus evidence eligibility (eligible_view,
              region): term lists, general definitions and contents rows are
              retrieval aids only; a distinctive anchor-4 element does not
              count in a negated or hedged sentence; one phrase satisfies
              one element; references to any existing annex resolve; a region
              with no topic evidence triggers a whole-plan search; if that
              finds nothing, the 'mention only' flag is set (finalize caps at
              1).  The search never replaces the region.
"""

import dataclasses  # per-criterion evidence views (cpu-0.7)
import json  # spec files
import math  # log scaling
import re  # heading patterns
from pathlib import Path  # spec paths

from .evidence import _NEG_IDIOM, FACETS, detect  # facet patterns, negation idioms and the sentence tagger (cpu-0.7 eligibility view)

from .relations import anchor_bounds, relational_features  # linked anchor facts (cpu-0.4)
from .retrieval import bm25_scores, criterion_query, find_absent, tokens  # shared retrieval code
from .text import normalize  # heading normalisation

FEATURE_VERSION = "feat-13"  # bump when any feature definition changes (feat-7: 'heading_elig' mode added; feat-8: E2/E3/E4 refined; feat-11: 'heading_a2' mode added; feat-12: 'heading_a3' mode added; feat-13: cpu-1.2.1 clause-aware scenario exclusions in 'heading_a3'; earlier modes' rows unchanged)
ELIGIBLE_MODES = ("heading_elig", "heading_elig_legneg", "heading_a2", "heading_a3")  # region modes that apply cpu-0.7 evidence eligibility ('_legneg': ablation keeping the legacy negation flag, E0 off; 'heading_a2': cpu-1.1 anchor-1/anchor-2 repair on top of 'heading_elig')
A2_MODES = ("heading_a2", "heading_a3")  # cpu-1.1 modes with the anchor-1 wording (E6), anchor-2 qualifier, repaired-core, no-double-count qualification and 2.1 scenario-indicator repairs
A3_MODES = ("heading_a3",)  # cpu-1.2: A2 repairs + scenario facts with denied hazard mentions excluded, the registered-risk sentence located by the plan's risk_id, and a metadata-conflict review flag
_CONTRAST = {"but", "however", "although", "though", "whereas", "while", "yet", "except"}  # words that end a negation's scope


def _denied(prefix: str) -> bool:
    """Is the phrase that follows `prefix` governed by a negation? (cpu-1.0 scope rule)

    The negation word must sit in the same clause (no , ; : between) with no
    contrast word in between, and either directly before the phrase (at most
    one word: 'no dependency analysis', 'not been tested') or across a short
    coordination ('no exercise or dependency analysis', 'nor a dependency
    analysis').  'No exercise occurred, but a dependency analysis was
    completed' does NOT deny the analysis.  Lexical rule; unsupported scope is
    left undenied (evidence kept, the sentence is still read by the model)."""
    m = re.search(r"\b(?:no|not|none|never|without|nor|neither)\b([^,;:]*)$", prefix)  # last negation word in the clause
    if not m:  # no negation in scope
        return False  # affirmed
    gap = m.group(1).split()  # words between the negation and the phrase
    if any(w in _CONTRAST for w in gap):  # 'no exercise, but ...' or 'not X although Y'
        return False  # scope ended
    return len(gap) <= 1 or (len(gap) <= 5 and any(w in ("or", "nor", "and") for w in gap))  # direct or coordinated negation


_NUMBER_ABBREV = re.compile(r"\bno\.\s*\d")  # 'Regulation No. 4': an abbreviation of 'number', not a negation
_HYPOTHETICAL = re.compile(r"\bin (?:the )?future\b|\b(?:may|might|could|would) (?:later |eventually )?be (?:cited|commissioned|prepared|developed|carried out|done|added)\b|\b(?:may|might|could) consider\b|\bconsider (?:developing|preparing|introducing)\b")  # future/hypothetical claims and vague aspirations ('If ... in future, it may be cited', 'We may consider developing ...'); a conditional trigger ('If flights stay suspended ...') is NOT hypothetical
_EXERCISE_VERB = re.compile(r"\bexercis(?:e|es|ed|ing) (?:the|its|their|his|her|this|that) (?:lead|powers?|authority|command|control|functions?|duties|role|responsibilit\w*)\b")  # 'exercises the lead': the verb, not an exercise event
_POINTER = re.compile(r"\b(?:is|are) (?:set out|listed|described|given|detailed|contained|shown) in (?:annex|appendix|section)\b")  # a sentence that only points to other material
_SECTION_REF = re.compile(r"\bsections?\s+(\d+(?:\.\d+)?)")  # 'section 8.3'
_ANNEX_ANY = re.compile(r"\bannex\s+([a-z])\b")  # a reference to any annex letter (legacy detection stops at a-d)


class AnchorSpace:
    """TF-IDF space fitted on the rubric text only (criteria + all anchors).

    The rubric is fixed domain knowledge available at inference, so fitting
    on it never touches held-out plan content.
    """

    def __init__(self, rubric):
        """Fit the vectorizer on every criterion text and anchor (English)."""
        from sklearn.feature_extraction.text import TfidfVectorizer  # lazy: CPU engine dependency only

        docs = [c["text_en"] for c in rubric.criteria] + [c["anchors"][s]["en"] for c in rubric.criteria for s in "01234"]  # fixed rubric corpus
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"(?u)\b\w[\w+-]*\b")  # word uni+bigrams (keeps 'no', 'not', 'h+1')
        self.vec.fit(docs)  # fit on the rubric only
        self.anchor_mat = {c["id"]: self.vec.transform([c["anchors"][s]["en"] for s in "01234"]) for c in rubric.criteria}  # per criterion: 5 anchor vectors

    def sims(self, cid: str, texts: list) -> list:
        """Max cosine similarity of any text to each of the criterion's anchors 0..4."""
        if not texts:  # nothing to compare
            return [0.0] * 5  # no similarity
        m = self.vec.transform(texts)  # sentence vectors (L2-normalised)
        s = (m @ self.anchor_mat[cid].T).toarray()  # cosine similarities (rows: texts, cols: anchors)
        return [float(x) for x in s.max(axis=0)]  # best match per anchor


def load_spec(path) -> dict:
    """Criterion facet spec without the description entry."""
    return {k: v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items() if not k.startswith("_")}  # cid -> spec


def eligible_view(pe, spec: dict, generic: frozenset = frozenset(), fix_negation: bool = True, anchor1: tuple = ()):
    """Per-criterion copy of the plan evidence with cpu-0.7 facet adjustments
    (lexical heuristics, labelled as such; the original sentences are untouched).

    E2 a generic topic phrase cannot be two facts: a core facet whose every
       match lies inside a match of a different, DISTINCTIVE anchor-4 facet is
       dropped ('dependency analysis' cannot be both the knock-on hazard and its
       cited source).  Distinct spans in one sentence keep all their facts
       ('When storage falls below 12 hours, the duty manager will declare
       Level 2' supplies a condition, threshold, position and level).
    E3 a distinctive anchor-4 element (not one of the generic elements shared
       by many criteria, such as dates or validation) does not count when it is
       itself denied (a negation word directly before it: 'No dependency
       analysis has been carried out') or when the sentence is hedged
       (proposed/vague wording).  A prohibition elsewhere in the sentence ('No
       procurement without approval under Regulation ...') does not deny it
       (cpu-0.8).  Adjacency to anchor-3 content is NOT required.
    E1b the verb 'exercise' ('exercises the lead') is not an exercise event.
    E1c a future/hypothetical claim ('If ... in future, it may be cited') is
       not evidence: its kind becomes 'hypothetical' and the region skips it.
    E0 'No. 4' (number abbreviation) is not a negation; the corrected flag
       replaces `negated` in the view, so every eligibility-mode feature uses it.
    E6 (cpu-1.1, `anchor1` from the spec's 'a1' entries, 'heading_a2' mode only)
       the rubric's own anchor-1 wording supplies no anchor element: when every
       match of facet X lies inside a match of the criterion's anchor-1
       pattern, X is dropped and the sentence carries 'anchor1_wording'
       instead ('The hospital has its own emergency plan' is 8.3 anchor 1
       "Says facilities have their own plans", not an identified facility
       plan; 'Costs are met from the operating budget' is 9.1 anchor 1
       "Funding is mentioned", not emergency procurement).  A sentence that
       also names the element outside that wording keeps it.
    Returns a PlanEvidence whose sentences carry the adjusted facets.
    """
    core, plus = spec["core"], spec["plus"]  # anchor-3 and anchor-4 elements
    neg = [bool(FACETS["negation"].search(_NUMBER_ABBREV.sub(" ", _NEG_IDIOM.sub(" ", s.match)))) if fix_negation else s.negated for s in pe.sentences]  # E0: negation without the 'No. <digit>' abbreviation (legacy flag when the ablation switches E0 off)
    adj = []  # adjusted facet sets
    masked = [s.match for s in pe.sentences]  # matching text per sentence (cpu-1.0: denied anchor-4 claims blanked; the original text is untouched)
    for s in pe.sentences:  # E2
        f = set(s.facets)  # mutable copy
        for c in core:  # each core element
            pspans = [m.span() for x in plus if x != c and x not in generic and x in f and x in FACETS for m in FACETS[x].finditer(s.match)]  # matches of OTHER, distinctive anchor-4 elements (a date or validation phrase never hides a core fact)
            if c in f and c in FACETS and pspans:  # possibly shadowed
                cs = [m.span() for m in FACETS[c].finditer(s.match)]  # its matches
                if cs and all(any(a >= x and b <= y for x, y in pspans) for a, b in cs):  # every match inside an anchor-4 phrase
                    f.discard(c)  # the phrase already counts once
        adj.append(f)  # keep
    for s in pe.sentences:  # E1b: the verb 'exercise' ('exercises the lead') does not name an exercise
        if "training" in adj[s.idx] and _EXERCISE_VERB.search(s.match) and not re.search(r"\btraining\b|\bdrills?\b|\btabletop\b|\bexercises? (?!the |its |their |his |her |this |that )", _EXERCISE_VERB.sub(" ", s.match)):  # its only 'training' match is the verb
            adj[s.idx].discard("training")  # not training evidence
    for s in pe.sentences:  # E3
        for x in plus:  # anchor-4 elements
            if x in generic or x in core or x not in adj[s.idx]:  # only distinctive anchor-4-only elements are gated
                continue  # untouched
            ms = list(FACETS[x].finditer(s.match)) if x in FACETS else []  # where the element was matched
            denied = bool(ms) and all(_denied(_NUMBER_ABBREV.sub(" ", s.match[:m.start()])) for m in ms)  # every mention negated within its clause (cpu-1.0 scope rule); a prohibition elsewhere in the sentence does not deny it
            if s.hedged or denied:  # proposed/vague wording, or the element itself is denied
                adj[s.idx].discard(x)  # does not count here
            if denied:  # cpu-1.0: the denied claim must not feed anchor similarity either
                for mm in ms:  # every denied mention
                    masked[s.idx] = masked[s.idx][:mm.start()] + " " * (mm.end() - mm.start()) + masked[s.idx][mm.end():]  # blank it (same length: offsets stay valid)
    for s in pe.sentences:  # E6 (cpu-1.1): anchor-1 wording is a mention, not an anchor element
        for a in anchor1:  # each anchor-1 pattern of this criterion (spec 'a1')
            x = a["drops"]  # the element the wording would otherwise supply
            if x not in adj[s.idx] or x not in FACETS:  # element absent: nothing to drop
                continue  # next pattern
            spans = [m.span() for m in re.finditer(a["pattern"], s.match)]  # anchor-1 wording in this sentence
            xs = [m.span() for m in FACETS[x].finditer(s.match)]  # where the element was matched
            if spans and xs and all(any(p <= u and v <= q for p, q in spans) for u, v in xs):  # every match is inside the anchor-1 wording
                adj[s.idx].discard(x)  # the wording does not supply the element
                adj[s.idx].add("anchor1_wording")  # but it does mention the topic (anchor 1)
    kind = ["hypothetical" if s.kind == "substantive" and _HYPOTHETICAL.search(s.match) else s.kind for s in pe.sentences]  # E1c: a future/hypothetical claim describes no arrangement of the plan
    return dataclasses.replace(pe, sentences=[dataclasses.replace(s, facets=frozenset(adj[s.idx]), negated=neg[s.idx], kind=kind[s.idx], match=masked[s.idx]) for s in pe.sentences])  # view (original span and text unchanged)


def _unresolved_pointer(s, pe) -> bool:
    """A sentence that only points to an annex/section the plan does not contain
    ('The exercise programme is set out in Annex G' with no Annex G): the
    material is unavailable, so the sentence is a mention, not evidence."""
    if not _POINTER.search(s.match):  # not a pointer sentence
        return False  # ordinary sentence
    refs = [c.upper() for c in _ANNEX_ANY.findall(s.match)] + _SECTION_REF.findall(s.match)  # what it points to
    return bool(refs) and not any(r in pe.by_ref for r in refs)  # nothing it points to exists


def _topic(s, spec: dict, terms: list) -> bool:
    """Does an eligible sentence speak about the criterion's topic (any spec element or search term)?"""
    names = set(spec["core"]) | set(spec["plus"]) | set(spec.get("partial", [])) | set(spec.get("weak", [])) | set(spec.get("weak2", [])) | set(spec.get("key", [])) | set(spec.get("must3", [])) | set(spec.get("neg", []))  # every element the anchors name
    return bool(s.facets & names) or any(t in s.match for t in terms)  # element or term present


GENERIC_MIN = 5  # an element named by >= 5 of the 44 criteria (position, date, timing, ...) cannot identify a topic


def generic_elements(spec_all: dict) -> frozenset:
    """Elements shared by many criteria in config/criterion_facets.json (derived from the config, not hard-coded)."""
    from collections import Counter  # counting

    c = Counter(e for v in spec_all.values() if isinstance(v, dict) for e in set(v.get("core", []) + v.get("plus", []) + v.get("key", []) + v.get("must3", []) + v.get("partial", []) + v.get("weak", []) + v.get("weak2", [])))  # criteria per element
    return frozenset(e for e, n in c.items() if n >= GENERIC_MIN)  # generic elements


def _topic_strict(s, spec: dict, terms: list, generic: frozenset) -> bool:
    """Whole-plan topic evidence: a search term at a word start AND a distinctive
    anchor element in the same eligible sentence ('A slick may reach the shore
    within 12 to 48 hours' for 2.2; not 'reverse-osmosis train' for 10.5)."""
    names = (set(spec["core"]) | set(spec["plus"]) | set(spec.get("partial", [])) | set(spec.get("weak", [])) | set(spec.get("weak2", [])) | set(spec.get("key", [])) | set(spec.get("must3", []))) - generic  # distinctive elements
    return bool(s.facets & names) and any(re.search(r"\b" + re.escape(t), s.match) for t in terms)  # both


def _qualifies(s, q: dict, distinct: bool = False) -> bool:
    """cpu-0.9 criterion-aware qualification (spec 'qualify', e.g. 10.5): an eligible
    sentence states the anchor's activity (paraphrases allowed: drill, rehearsal,
    tabletop, simulation ...) TOGETHER WITH a programme element (a configured facet
    such as a cadence/schedule or a position, or named participant groups).  A
    keyword list, a dispatch/logistics paragraph or the verb 'exercises the lead'
    does not qualify.  Example: 'Duty managers rehearse the evacuation each March'.

    distinct (cpu-1.1, 'heading_a2'): one phrase is one fact.  The participant,
    cadence and description tests read the sentence with the activity phrase
    blanked, so 'Staff will be trained' (anchor 1, "Training is mentioned")
    no longer qualifies because the word 'staff' inside its own activity
    phrase cannot also be its participants; 'All duty officers attend a
    tabletop exercise' still qualifies (participants outside the activity)."""
    m = _EXERCISE_VERB.sub(" ", s.match)  # drop the verb sense of 'exercise'
    if s.kind != "substantive" or not re.search(q["activity"], m):  # no eligible activity statement
        return False  # not a provision
    rest = re.sub(q["activity"], lambda mm: " " * len(mm.group(0)), m) if distinct else m  # cpu-1.1: activity phrase blanked before the programme tests (no double counting)
    content = bool(re.search(q["description_distinct"], m)) if distinct and q.get("description_distinct") else False  # cpu-1.1 F6: 'trained in/on <content>' describes the training content (the verb and its object, read on the full sentence)
    return content or bool(s.facets & set(q.get("programme_facets", []))) or bool(re.search(q.get("participants", r"(?!)"), rest)) or bool(re.search(q.get("cadence", r"(?!)"), rest)) or bool(re.search(q.get("description", r"(?!)"), rest))  # schedule/position/held-exercise facet, participants, a cadence, or (cpu-1.0) a described purpose/content: anchor 2 needs no date or participants


def _substantive_heading(heading: str, core: list) -> bool:
    """A heading that is itself a short structured statement (>= 6 words with
    digits or at least two anchor-3 elements) can carry evidence; a bare topic
    name ('Training and exercises') cannot."""
    f = detect(heading)[1]  # facets of the heading text
    return len(heading.split()) >= 6 and (bool(re.search(r"\d", heading)) or len(f & set(core)) >= 2)  # structured statement


def region(pe, crit: dict, spec: dict, terms: dict, mode: str, top_k: int = 3) -> tuple:
    """(sentence indices, provenance) for a criterion's evidence region.

    In 'heading_elig' mode only eligible sentences (kind 'substantive') enter
    the region; rejected spans are listed in the provenance, and
    cross-references to any existing annex letter are followed."""
    elig = mode in ELIGIBLE_MODES  # cpu-0.7 eligibility
    ok = (lambda i: pe.sentences[i].kind == "substantive") if elig else (lambda i: True)  # sentence filter
    if mode == "full":  # every sentence
        return list(range(len(pe.sentences))), {"mode": "full", "units": [u["ref"] for u in pe.units]}  # whole plan
    rx = re.compile(spec["headings"])  # heading pattern from the spec
    units = [u["ref"] for u in pe.units if rx.search(normalize(u["heading"])) or rx.search(normalize(u["ref"]))]  # units with a matching heading (or annex letter)
    how = "heading"  # provenance
    if not units:  # no matching heading: rank units by BM25 instead
        q = criterion_query(crit, terms, pe.language)  # rubric text + anchors + terms
        docs = [tokens(u["heading"]) * 2 + tokens(u["text"]) for u in pe.units]  # heading counted twice
        sc = bm25_scores(q, docs)  # scores
        order = sorted(range(len(pe.units)), key=lambda i: (-sc[i], i))  # best first, ties by position
        units = [pe.units[i]["ref"] for i in order[:top_k] if sc[i] > 0]  # top units with overlap
        how = "bm25"  # provenance
    idx = [i for r in units for i in pe.by_ref.get(r, []) if ok(i)]  # (eligible) sentences of the chosen units
    rejected = [i for r in units for i in pe.by_ref.get(r, []) if not ok(i)]  # cpu-0.7: ineligible sentences of the region
    added = []  # units reached through cross-references
    if mode == "heading" or elig:  # one hop of cross-reference expansion
        for i in list(idx):  # sentences of the region
            refs = list(pe.sentences[i].xrefs) + ([c.upper() for c in _ANNEX_ANY.findall(pe.sentences[i].match)] if elig else [])  # legacy refs (+ any annex letter in eligibility mode)
            for x in refs:  # units it points to
                if x in pe.by_ref and x not in units and x not in added and x != pe.sentences[i].ref:  # new, existing unit (a missing annex stays unresolved)
                    added.append(x)  # remember
        idx += [i for r in added for i in pe.by_ref[r] if ok(i)]  # add their (eligible) sentences
    prov = {"mode": mode, "how": how, "units": units, "xref_units": added}  # provenance
    if elig:  # rejected spans are part of the provenance
        prov["rejected"] = [{"ref": pe.sentences[i].ref, "start": pe.sentences[i].start, "end": pe.sentences[i].end, "kind": pe.sentences[i].kind} for i in rejected]  # what was not counted, and why
    return sorted(set(idx)), prov  # document order


def _anchor2_met(sents: list, a2: dict) -> bool:
    """cpu-1.1 anchor-2 qualifier (spec 'a2', derived from the anchor-2 text).

    Anchor 1 of many criteria is the topic merely named ("Says shortfalls
    'will be addressed'", "Funding is mentioned"); anchor 2 adds something
    concrete (how a shortfall is closed, a figure, a deputy named).  Met when
    a region sentence carries a 'topic' element and, if 'with' (facets) or
    'with_pattern' (regex over the matching text) is given, a sentence in the
    same window (1 = the sentence itself, 3 = it and its neighbours in the
    same unit) carries one of them.  'assertive' ignores hedged or negated
    sentences on both sides.  Example (5.3, with quantity, window 1): 'A
    shortfall of boom is likely' -> not met; 'need 9,000, available 5,000, a
    shortfall of 4,000' -> met."""
    tops, withs, suff = set(a2["topic"]), set(a2.get("with", [])), set(a2.get("sufficient", []))  # required elements; 'sufficient' elements meet anchor 2 on their own (8.3: an identified facility plan)
    wrx = re.compile(a2["with_pattern"]) if a2.get("with_pattern") else None  # optional extra wording
    half = (int(a2.get("window", 1)) - 1) // 2  # neighbours on each side
    ok = (lambda s: not (s.hedged or s.negated)) if a2.get("assertive") else (lambda s: True)  # sentence filter
    if a2.get("all_of"):  # region-level requirement (5.2: a need statement AND an availability statement, anywhere in the region)
        return all(any(ok(s) and (s.facets & set(g)) for s in sents) for g in a2["all_of"])  # every group stated somewhere
    for j, s in enumerate(sents):  # every region sentence
        if not (s.facets & tops) or not ok(s):  # no (assertive) topic statement
            continue  # next
        if s.facets & suff:  # an element that alone meets anchor 2
            return True  # met
        if not withs and wrx is None:  # the topic element alone is what anchor 2 needs
            return True  # met
        win = [t for t in sents[max(0, j - half):j + half + 1] if t.ref == s.ref]  # same-unit window
        if any(ok(t) and ((t.facets & withs) or (wrx is not None and wrx.search(t.match))) for t in win):  # the anchor-2 addition is there
            return True  # met
    return False  # anchor-1 level only


def _frac(have: set, need: list) -> float:
    """Share of the required facets present (1.0 when nothing is required)."""
    return sum(1 for f in need if f in have) / len(need) if need else 1.0  # coverage


def rule_level(f: dict) -> int:
    """Baseline A: transparent facet scorer, 0..4, from facet coverage only.

    absent -> 0; key element missing -> 0/1 (spec 'key'/'weak'); no core
    element -> 1 (2 with a 'partial' element); some core elements,
    or all but never together, or a must-have (spec "must3") element not
    asserted -> 2; all core elements together in one
    3-sentence window -> 3; and every 'plus' element present -> 4.  Hedged
    best evidence lowers the level by one (never below 1).
    """
    if f["fac_absent"]:  # nothing found by the broad search
        return 0  # absence convention
    if f["fac_key_missing"]:  # the anchor-defining element is absent from the region
        return int(f["fac_key_level"])  # 1 with a weak element (e.g. vague trigger), else 0
    if f["fac_core_region"] == 0:  # topic present, none of the required elements
        return 2 if f["fac_partial"] else 1  # e.g. agreements named by title only (9.2 anchor 2) vs mentioned only
    level = 3 if f["fac_core_window"] >= 1 and not f["fac_must3_missing"] else 2  # all elements together (and the must-have one asserted) vs partial
    if level == 3 and f["fac_plus_region"] >= 1:  # anchor-4 additions present too
        level = 4  # top anchor
    if f["fac_best_hedged"] and level > 1:  # the best evidence is hedged/proposed
        level -= 1  # one level lower
    level = min(level, int(f.get("fac_count_cap", 4)))  # count rule (e.g. 10.3 with only one of two required items)
    if f.get("fac_sequence_violations", 0):  # explicit timing contradiction (structured.timing_constraints)
        level = min(level, 2)  # no sequence with timings throughout
    if f.get("fac_mention_only"):  # cpu-0.7: only a heading, term list or unrelated text (key absent from legacy rows)
        level = min(level, 1)  # anchor 1: mentioned
    if f.get("fac_a2_missing"):  # cpu-1.1: the topic is only named (anchor-2 qualifier unmet; key absent from earlier modes)
        level = min(level, 1)  # anchor 1: mentioned
    return level  # 0..4


def best_evidence(pe, idx: list, spec: dict) -> dict:
    """Region sentence carrying the most core elements (assertive preferred).

    Returns the ORIGINAL sentence span with the facets it supports and the
    core facets missing from it, or None when no sentence carries any core
    element (the caller then reports missing evidence, never a made-up quote).
    """
    core, plus = spec["core"], spec["plus"]  # required elements
    best, key = None, None  # current best and its sort key
    for i in idx:  # every region sentence
        s = pe.sentences[i]  # sentence
        n_core = sum(1 for f in core if f in s.facets)  # core elements in it
        if n_core == 0 or len(s.text.split()) < 3:  # unsupported or too short to quote
            continue  # skip
        k = (n_core, not (s.hedged or s.negated), sum(1 for f in plus if f in s.facets), -i)  # more core, assertive, more plus, earlier
        if key is None or k > key:  # better
            best, key = s, k  # keep
    if best is None:  # nothing supports the criterion
        return None  # no evidence
    return {"ref": best.ref, "start": best.start, "end": best.end, "quote": best.text, "supports": sorted(f for f in core + plus if f in best.facets), "missing_core": sorted(f for f in core if f not in best.facets), "hedged": best.hedged, "negated": best.negated}  # evidence record


def criterion_row(pe, crit: dict, spec: dict, terms: dict, facts: dict, anchors: AnchorSpace, mode: str = "heading", generic: frozenset = frozenset()) -> dict:
    """Features, region text, evidence and rule level for one plan x criterion."""
    cid = crit["id"]  # criterion ID
    elig = mode in ELIGIBLE_MODES  # cpu-0.7 evidence eligibility
    a2mode = mode in A2_MODES  # cpu-1.1 anchor repairs
    if a2mode and spec.get("core_a2"):  # cpu-1.1 repaired anchor-3 element list (e.g. 2.1: the risk-register ID is the anchor-4 addition, not an anchor-3 element)
        spec = {**spec, "core": spec["core_a2"]}  # local copy; the shared spec is untouched
    if elig:  # per-criterion facet adjustments (E2, E3; E6 in 'heading_a2')
        pe = eligible_view(pe, spec, generic, fix_negation=not mode.endswith("_legneg"), anchor1=tuple(spec.get("a1", [])) if a2mode else ())  # view; the shared index is untouched
    idx, prov = region(pe, crit, spec, terms, mode)  # evidence region
    mention_only = False  # cpu-0.7/0.8: no eligible sentence in the region and no topic evidence elsewhere (finalize caps at anchor 1)
    if elig:  # E4/E5: a region without topic evidence
        tl = [normalize(t) for t in terms.get("ar" if pe.language == "ar" else "en", [])]  # search terms
        if not any(not _unresolved_pointer(pe.sentences[i], pe) for i in idx):  # cpu-0.8: no eligible sentence at all (empty body, or only pointers to missing material); a body without topic keywords is NOT treated as absent (assumptions and stand-down rules are often written without them)
            strong = [s for s in pe.sentences if s.kind == "substantive" and s.ref not in prov["units"] and _topic_strict(s, spec, tl, generic) and not _unresolved_pointer(s, pe)]  # substantive topic evidence elsewhere (whole-plan search, annexes included)
            heads = {u["ref"]: u["heading"] for u in pe.units}  # unit headings
            if strong:  # real topic content under another heading: no cap, region unchanged (the model judges as before)
                prov["topic_evidence_elsewhere"] = sorted({s.ref for s in strong}, key=lambda r: pe.by_ref[r][0])  # where it was found (provenance only)
            elif any(_substantive_heading(heads[r], spec["core"]) for r in prov["units"] if r in heads):  # a heading that states facts
                prov["substantive_heading"] = True  # not a bare topic name: no cap
            else:  # nothing beyond a heading, a term list or unrelated text
                mention_only = True  # anchor 1 at most
        q = spec.get("qualify")  # cpu-0.9 criterion-aware qualification (config)
        if q and not mention_only and not prov.get("substantive_heading") and not any(_qualifies(pe.sentences[i], q, a2mode) for i in idx):  # the region holds no qualifying provision
            found = [s.ref for s in pe.sentences if s.ref not in prov["units"] and _qualifies(s, q, a2mode)]  # whole-plan search (annexes, renamed headings)
            if found:  # a real provision elsewhere: no ceiling, region unchanged
                prov["qualified_elsewhere"] = sorted(set(found), key=lambda r: pe.by_ref[r][0])  # provenance only
            elif not any(_substantive_heading(u["heading"], spec["core"]) for u in pe.units if u["ref"] in prov["units"]):  # the heading does not state the facts either
                mention_only = True  # anchor 1 at most (the body is unrelated or only names the topic)
                prov["unqualified"] = q["why"]  # which anchor rule decided it
        prov["search_scope"] = "region units + one cross-reference hop; whole plan when the region has no topic evidence"  # documented scope
    sents = [pe.sentences[i] for i in idx]  # region sentences
    absent, hits = find_absent(pe.units, terms, pe.language)  # broad absence search (same rule as the LLM path)
    have = set().union(*[s.facets for s in sents]) if sents else set()  # facets anywhere in the region
    assertive = set().union(*[s.facets for s in sents if not (s.hedged or s.negated)]) if sents else set()  # facets in assertive sentences
    core, plus, neg = spec["core"], spec["plus"], spec.get("neg", [])  # spec lists
    best_sent = max((_frac(set(s.facets), core) for s in sents), default=0.0)  # best single sentence
    win = 0.0  # best 3-sentence window within one unit
    for j in range(len(sents)):  # window start
        w = [s for s in sents[j:j + 3] if s.ref == sents[j].ref]  # same-unit window
        win = max(win, _frac(set().union(*[s.facets for s in w]), core))  # coverage
    plan_have = set().union(*[s.facets for s in pe.sentences if not elig or s.kind == "substantive"]) if pe.sentences else set()  # facets anywhere in the plan (eligible sentences only in cpu-0.7 mode)
    key, weak, weak2 = spec.get("key", []), spec.get("weak", []), spec.get("weak2", [])  # anchor-defining element(s), if any
    key_missing = bool(key) and not any(k in have for k in key)  # none of them in the region's TEXT (a heading locates a topic, it does not prove it)
    key_level = (2 if any(w in have for w in weak2) else 1 if any(w in have for w in weak) else 0) if key_missing else 4  # 2 = anchor-2 substitute (e.g. qualitative trigger), 1 = weak mention, 0 = nothing
    cc = spec.get("count_caps")  # separately required elements (e.g. 10.3 distribution list + version table)
    typed = facts["cpu"]["governance"]["exists"]  # typed existence: content or resolved cross-reference only (structured.governance_evidence)
    n_present = sum(1 for x in cc["facets"] if (typed[x] if x in typed else x in plan_have)) if cc else None  # how many exist (headings and promises never count)
    count_cap = cc["caps"][n_present] if cc and n_present < len(cc["caps"]) else 4  # anchor-defined ceiling (4 = none)
    seq = len(facts["cpu"]["timing"]) if spec.get("sequence") else 0  # explicit timing contradictions in phase units
    must3 = spec.get("must3", [])  # elements anchor 3 cannot do without
    must3_missing = bool(must3) and not any(m in assertive for m in must3)  # none asserted (negated/hedged mentions do not count)
    a2 = spec.get("a2") if a2mode else None  # cpu-1.1 anchor-2 qualifier (config, derived from the anchor-2 text)
    a2_topic = bool(a2) and any(s.facets & (set(a2["topic"]) | {"anchor1_wording"}) for s in sents)  # cpu-1.1 F1: the topic (or the criterion's anchor-1 wording) is mentioned in the region, hedged or not; anchor 1 presupposes a mention
    a2_missing = a2_topic and not absent and not _anchor2_met(sents, a2)  # mentioned, but no region sentence carries what anchor 2 adds
    ev = best_evidence(pe, idx, spec)  # supporting sentence
    if cc:  # count-rule criteria quote what was actually counted, with its evidence type
        counted = [i for x in cc["facets"] for i in facts["cpu"]["governance"].get(x, []) if i["type"] in ("content", "xref") and i.get("start") is not None]  # typed spans
        sent = [i for i in counted if i["end"] - i["start"] < 400] or counted  # prefer sentence-sized spans over whole annex lists
        ev = {"ref": sent[0]["ref"], "start": sent[0]["start"], "end": sent[0]["end"], "quote": sent[0]["text"], "supports": sorted({x for x in cc["facets"] if any(i in counted for i in facts["cpu"]["governance"].get(x, []))}), "missing_core": sorted(x for x in cc["facets"] if not facts["cpu"]["governance"]["exists"].get(x)), "hedged": False, "negated": False, "evidence_type": sent[0]["type"]} if sent else None  # never a heading's credit with an unrelated quote
    n = max(len(sents), 1)  # region size
    f = {  # feature dict
        "fac_absent": float(absent),  # broad search found nothing
        "fac_term_hits": math.log1p(len(hits)),  # how many search terms occur
        "fac_core_region": _frac(have, core),  # core elements anywhere in region
        "fac_core_assertive": _frac(assertive, core),  # core elements in assertive sentences
        "fac_core_sentence": best_sent,  # co-located in one sentence
        "fac_core_window": win,  # co-located in a 3-sentence window
        "fac_core_plan": _frac(plan_have, core),  # anywhere in the plan (full-document scan)
        "fac_plus_region": _frac(have, plus),  # anchor-4 additions in region
        "fac_plus_colocated": _frac(set().union(*[s.facets for s in sents if any(c in s.facets for c in core)]) if sents else set(), plus),  # plus elements next to core ones
        "fac_neg_present": float(any(x in have for x in neg)),  # anchor-1 wording present
        "fac_hedge_rate": sum(s.hedged for s in sents) / n,  # hedged share of region
        "fac_negation_rate": sum(s.negated for s in sents) / n,  # negated share of region
        "fac_best_hedged": float(bool(ev and ev["hedged"])),  # best evidence is hedged
        "fac_best_negated": float(bool(ev and ev["negated"])),  # best evidence is negated
        "fac_region_size": math.log1p(len(sents)),  # region size
        "fac_validated_region": float(any("validated" in s.facets for s in sents)),  # exercise/event evidence in region
        "fac_dated_region": float(any("date" in s.facets for s in sents)),  # dated evidence in region
        "fac_key_missing": float(key_missing),  # anchor-defining element absent from the region
        "fac_key_level": float(key_level),  # implied ceiling (4 = none)
        "fac_count_cap": float(count_cap),  # count-rule ceiling (4 = none)
        "fac_sequence_violations": float(seq),  # explicit timing contradictions (7.4)
        "fac_partial": float(any(x in have for x in spec.get("partial", []))),  # anchor-2 element present
        "fac_must3_missing": float(must3_missing),  # anchor-3 must-have element not asserted in the region
    }
    if elig:  # cpu-0.7 flag (absent from legacy rows so their columns are unchanged)
        f["fac_mention_only"] = float(mention_only and not absent)  # no eligible topic evidence beyond a heading/term list
    if a2mode:  # cpu-1.1 flag (only in 'heading_a2' rows, so earlier modes keep their columns)
        f["fac_a2_missing"] = float(a2_missing)  # topic present only at anchor-1 level (anchor-2 qualifier unmet)
    sims = anchors.sims(cid, [s.match for s in sents])  # anchor similarities 0..4
    ex = [math.exp(8 * v) for v in sims]  # softmax weights (temperature fixed a priori)
    f.update({f"anc_s{k}": sims[k] for k in range(5)})  # raw similarities
    f["anc_expected"] = sum(k * w for k, w in enumerate(ex)) / sum(ex)  # similarity-weighted anchor level
    f["anc_gap43"], f["anc_gap32"], f["anc_gap21"] = sims[4] - sims[3], sims[3] - sims[2], sims[2] - sims[1]  # gaps between competing anchors
    f.update({f"pln_{k}": float(v) for k, v in pe.stats.items() if k != "n_sentences"})  # plan-level statistics
    f["pln_res_citations"] = math.log1p(pe.stats["res_citations"])  # log count
    f.update(check_features(cid, facts, mode))  # deterministic facts
    f["rule_level"] = float(rule_level(f))  # baseline A level as a feature
    rel, rel_facts = relational_features(pe, cid, idx)  # linked anchor facts (zeros where not applicable)
    f.update(rel)  # 'rel_*' group (used only by configurations that select it)
    f.update({f"lvl_{k}": float(f["rule_level"] == k) for k in range(5)})  # 'lvl_*' group: highest anchor level the facets support, one-hot (non-linear in level)
    lo, hi, why, span = anchor_bounds(cid, rel, rel_facts)  # symmetric anchor consistency (3.2 / 3.5)
    out = {"features": f, "text": " ".join(s.match for s in sents), "evidence": ev, "region": prov, "rule_level": int(f["rule_level"]), "absent_search": hits, "bounds": {"floor": lo, "ceiling": hi, "why": why, "span": span}, "relations": rel_facts}  # row content
    if a2:  # cpu-1.1 anchor-2 provenance (what was required and whether it was met)
        out["anchor2"] = {"missing": a2_missing, "topic": a2["topic"], "with": a2.get("with", []), "why": a2["why"], "method": "lexical heuristic derived from the rubric anchor-2 text, not a record check"}  # reviewer-readable
    if elig:  # cpu-0.7 eligibility provenance
        out["eligibility"] = {"mention_only": bool(f["fac_mention_only"]), "rejected": prov.get("rejected", []), "topic_evidence_elsewhere": prov.get("topic_evidence_elsewhere", []), "substantive_heading": prov.get("substantive_heading", False), "qualified_elsewhere": prov.get("qualified_elsewhere", []), "unqualified": prov.get("unqualified"), "search_scope": prov["search_scope"], "method": "lexical heuristic (evidence eligibility), not a record check"}  # what was counted and searched
    return out  # row content


def check_features(cid: str, facts: dict, mode: str = "heading") -> dict:
    """Deterministic check facts as features (0/1 or shares).

    cpu-1.1 ('heading_a2'): the 2.1 scenario share becomes an indicator with
    the SAME definition as the existing 2.1 code cap (finalize: share 0).
    Anchors 0-1 of 2.1 describe a plan written for a DIFFERENT scenario; a
    passing mention of another hazard (an oil-spill plan naming the water
    intake once: share 0.75) or a multi-hazard plan that also covers its
    registered hazard (a hospital-surge plan: share 0.25) is not that, but the
    raw share let a linear model read it as part of the way to 'different
    scenario' and propose an unsupported 2.1 fail.  1 = the registered hazard
    appears in the scenario text (or unknown), 0 = it never does.  (A first
    cpu-1.1 freeze used 'share >= 0.5'; that produced an estimate-only 2.1
    fail on the multi-hazard PLN-HLT-004 and was superseded before release.)"""
    cap = facts["caps"].get(cid)  # code cap for this criterion
    fail = any(x["criterion"] == cid for x in facts["found_fails"])  # code-found fail
    out = {"chk_cap": float(cap[0]) / 4 if cap else 1.0, "chk_found_fail": float(fail)}  # generic
    out["chk_overstated"] = float(cid in ("5.2", "5.3") and any(x["possible_overstatement"] for x in facts["inventory_sentences"]))  # quantity above records
    share = facts["cpu"]["scenario"]["share_registered"] if cid == "2.1" else None  # 2.1 heuristic input (None = not applicable or unknown)
    out["chk_scenario_share"] = 1.0 if share is None else ((1.0 if share > 0 else 0.0) if mode in A2_MODES else share)  # 2.1 heuristic (1 = consistent or unknown); cpu-1.1 indicator, same definition as the 2.1 code cap
    out["chk_unagreed_aid"] = float(cid == "9.2" and bool(facts["cpu"]["unagreed_mutual_aid"]))  # 9.2 heuristic
    out["chk_available_overstated"] = float(cid in ("5.2", "5.3") and any(x["overstated"] for x in facts["cpu"]["availability"]))  # stated availability above the cited record
    out["chk_bilingual_agree"] = float(cid == "10.4" and facts["bilingual"]["status"] == "numbers_agree")  # 10.4: both versions agree
    return out  # dict
