"""Typed, source-anchored evidence for three rubric areas where keyword
presence was not enough (engine cpu-0.3).

governance_evidence(pe)
    10.3 needs a distribution LIST and version CONTROL.  Every item found is
    typed and keeps its source span:
      content        - the text itself shows it (a plan 'sent to' named
                       recipients, 'controlled copies go to ...', a list of at
                       least three recipient entries, 'Version 1.2 (date)');
      xref           - 'Distribution by position is in Annex D' AND annex D
                       exists and holds a list of entries;
      xref_unresolved- the cross-referenced annex is missing or empty;
      heading        - a heading names the topic but its unit holds no such
                       content (a topical mention, never proof);
      promise        - hedged / future wording ('a distribution list will be
                       prepared'), never proof.
    Only 'content' and 'xref' count as existing (rubric 10.3 anchors 0/1:
    "neither ..." / "only one of the two is present").
agreement_coverage(pe, evaluation_date)
    9.2: reliance on mutual aid is matched to agreements on provider, service,
    exclusions and status, across the whole plan:
      reliance   clause with mutual-aid wording that is not negated; its
                 provider ('neighbouring X', 'from X') and service (what is
                 sent/provided) are extracted; position titles are kept as
                 the ACTOR, never as provider evidence;
      agreement  clause with an agreement reference (or a named agreement /
                 arrangement); provider, service, exclusions ('excluding
                 X'), status (proposed / unsigned / draft -> not in force;
                 'valid until <date>' before the evaluation date -> expired).
      covered    an in-force agreement whose provider matches (a distinctive
                 provider word in common) and whose service matches or is
                 general mutual aid, without an exclusion of that service;
      unaddressed no agreement in force covers it -> the 9.2 automatic fail
                 (still a lexical judgement: flagged cpu_heuristic);
      unresolved the clause names an agreement that cannot be inspected (a
                 missing annex), or only an expired agreement covers it ->
                 review flag, no fail.
timing_constraints(pe, refs)
    7.4: explicit contradictions only - an action that starts after its own
    deadline in one sentence ('from H+12 ... by H+6'), or an action timed
    before an event it is stated to follow ('at H+2 ... after ... at H+6').
    Reordered sentences with unchanged timestamps are NOT contradictions;
    a deadline is not a start time.
"""

import re  # patterns
from datetime import date  # agreement validity

from .checks import AGREEMENT_REF, _AR_DIGITS  # shared patterns
from .evidence import FACETS, MUTUAL_AID, _POSITION, sentence_spans  # shared facets and sentence spans
from .text import normalize  # matching normalisation

STRUCTURED_VERSION = "st-1"  # bump when any rule here changes

_MONTHS = {m: i for i, m in enumerate("january february march april may june july august september october november december".split(), 1)}  # month numbers
_FUTURE = re.compile(r"\bwill be (?:prepared|developed|drafted|issued|set up|established|kept)|\bto be (?:prepared|developed|issued|established)|\bnot yet\b")  # future promise (not evidence that something exists)
_HEDGE = re.compile(r"\bwill be (?:prepared|developed|drafted|agreed|signed|issued|set up|established)|\bto be (?:prepared|developed|agreed|signed|confirmed)|\bproposed\b|\bunsigned\b|\bdraft\b|\bbeing (?:negotiated|drafted|prepared)|\bnot yet\b|\bpending\b|\bin principle\b")  # promise / not in force


def _span(pe, s) -> dict:
    """Source span of a sentence (unit ref + offsets + original text)."""
    return {"ref": s.ref, "start": s.start, "end": s.end, "text": s.text}  # quotable span


# ------------------------------------------------------------- governance (10.3)

_SENT_TO = re.compile(r"\b(?:plan|copies|copy|document|this version)\b[^.;]{0,60}?\b(?:is|are)?\s*(?:sent|issued|circulated|distributed|given) to\b|\bcontrolled copies\b[^.]{0,20}\b(?:go|are sent|are issued) to\b|\bcopies (?:go|are sent|are issued) to\b")  # the PLAN goes to recipients (not 'distribution of water')
_DIST_XREF = re.compile(r"\bdistribution(?: list| by position)?\b[^.]{0,40}?\b(?:is |are )?(?:in|at|see|listed in|shown in) annex ([a-z])\b")  # 'Distribution by position is in Annex D'
_VERSION = re.compile(r"\bversions?\s*:?\s*(?:history\s*:?\s*)?\d+\.\d+\b|\b\d+\.\d+\s*\((?:\d{1,2}\s+)?[a-z]+\s+\d{4}\)|\bversion\s+(?:table|history)\b[^.]{0,30}\d+\.\d+|\bdraft version \d+\.\d+")  # concrete version information
_DIST_WORD = re.compile(r"\bdistribution\b|\bcopies\b")  # topical mention
_VERSION_WORD = re.compile(r"\bversions?\b|\bversion control\b")  # topical mention


def _list_entries(text: str) -> int:
    """Number of short list entries (semicolon/line separated, <= 10 words, each naming an actor)."""
    items = [i.strip() for i in re.split(r";|\n", text) if i.strip()]  # candidate entries
    if len(items) < 3:  # a list needs several entries
        return 0  # not a list
    actor = re.compile(r"\b" + _POSITION + r"\b|\b(?:office|authority|company|utility|municipality|police|civil defen[cs]e|hospital|ministry|department|centre|room|division)s?\b")  # an entry names a position or body
    ok = [i for i in items if len(i.split()) <= 10 and actor.search(normalize(i))]  # actor entries
    return len(ok) if len(ok) >= 3 else 0  # count only real lists


def governance_evidence(pe) -> dict:
    """Typed evidence for 'distribution' and 'version' (see module docstring).

    Returns {"distribution": [items], "version": [items], "exists": {...}}
    where every item has a type and a source span.
    """
    units = {u["ref"]: u for u in pe.units}  # units by ref
    out = {"distribution": [], "version": []}  # typed items
    for s in pe.sentences:  # sentence-level evidence
        m = normalize(s.text).translate(_AR_DIGITS)  # match text
        hedged = bool(_HEDGE.search(m))  # promise / not in force
        if _SENT_TO.search(m):  # the plan goes to recipients
            out["distribution"].append({"type": "promise" if hedged else "content", **_span(pe, s)})  # typed
        x = _DIST_XREF.search(m)  # cross-reference to an annex
        if x:  # 'Distribution ... in Annex D'
            tgt = units.get(x.group(1).upper())  # referenced annex
            ok = bool(tgt) and _list_entries(tgt["text"]) > 0  # annex exists and holds a list
            out["distribution"].append({"type": "promise" if hedged else ("xref" if ok else "xref_unresolved"), "target": x.group(1).upper(), **_span(pe, s)})  # typed
        if _VERSION.search(m):  # concrete version information ('draft version 0.7' is still a version number)
            out["version"].append({"type": "promise" if _FUTURE.search(m) else "content", **_span(pe, s)})  # only future wording is a promise
    for u in pe.units:  # list-shaped units introduced by a distribution heading
        h = normalize(u["heading"])  # heading
        if _DIST_WORD.search(h) and _list_entries(u["text"]) > 0:  # heading locates, the list proves
            out["distribution"].append({"type": "content", "ref": u["ref"], "start": 0, "end": len(u["text"]), "text": u["text"], "entries": _list_entries(u["text"])})  # the list itself
    for key, rx in (("distribution", _DIST_WORD), ("version", _VERSION_WORD)):  # bare headings
        for u in pe.units:  # every unit
            if rx.search(normalize(u["heading"])) and not any(i["ref"] == u["ref"] and i["type"] in ("content", "xref") for i in out[key]):  # names the topic, shows none
                out[key].append({"type": "heading", "ref": u["ref"], "start": None, "end": None, "text": u["heading"]})  # topical mention only
    out["exists"] = {k: any(i["type"] in ("content", "xref") for i in out[k]) for k in ("distribution", "version")}  # counted existence
    return out  # typed evidence


# --------------------------------------------------------------- agreements (9.2)

_GENERIC = set("the a an and or of to in on for by with from under at as is are be will when if who which that this these those its their any each every all neighbouring neighboring local other city regional national al sahil madinat emirate emirates authority authorities company companies office offices service services body bodies agency agencies organisation organisations organization partner partners".split())  # words that do not identify a provider or service
_SERVICE_GENERIC = set("mutual aid help support assistance resources resource asked request requested requests send sends provide provides provided supply supplies supplied when needed if necessary agreement agreements arrangement arrangements".split()) | _GENERIC  # words that do not identify a service
_EXCLUDE = re.compile(r"\b(?:excluding|except(?: for)?|does not cover|not covering|other than)\s+([a-z][a-z -]{2,60})")  # explicit exclusion
_VALID_UNTIL = re.compile(r"\bvalid (?:until|to|through)\s+(\d{1,2})\s+([a-z]+)\s+(\d{4})")  # 'valid until 30 June 2027'
_ANNEX_REF = re.compile(r"\bannex ([a-z])\b")  # annex reference
_PROVIDER = re.compile(r"\b(?:from|with|by|provided by|supplied by)\s+((?:the )?(?:[a-z-]+ ){0,5}?[a-z-]+?)(?=\s+(?:under|as|when|if|valid|for|to|within)\b|[,.;:]|$)")  # 'from neighbouring health authorities'
_NEIGHBOUR = re.compile(r"\b(neighbou?ring (?:[a-z-]+ ){0,2}?(?:authorit\w*|utilit\w*|emirates?|hospitals?|services?|municipalit\w*|councils?))")  # provider named as neighbouring X


_OBJECT = re.compile(r"\b(?:send|sends|provide|provides|supply|supplies|lend|lends|deploy|deploys|deliver|delivers)\s+((?:[a-z-]+ ){0,5}?[a-z-]+?)(?=\s+(?:as|from|to|when|if|under|within|for)\b|[,.;]|$)")  # object of a supply verb
_REF_ANY = re.compile(r"\b[a-z]{2,5}(?:-[a-z0-9]{1,6}){2,4}\b")  # agreement-style codes in match text (lower case)


def _stem(w: str) -> str:
    """Crude singular form ('authorities' -> 'authority', 'staff' unchanged)."""
    return re.sub(r"ies$", "y", w) if w.endswith("ies") else (w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w)  # plural -> singular


def _terms(text: str, generic: set) -> set:
    """Distinctive content words (stemmed) of a phrase."""
    return {_stem(w) for w in re.findall(r"[a-z][a-z-]{2,}", text) if w not in generic and _stem(w) not in generic}  # identifying words


def _parse_clause(c: str) -> dict:
    """Provider / service / actor / status / exclusions of one clause (match text)."""
    actor = [m.group(0) for m in re.finditer(r"(?:\b[a-z-]+ ){0,4}\b" + _POSITION + r"\b", c)]  # position titles: the actor, kept separately
    no_actor = re.sub(r"(?:\b[a-z-]+ ){0,4}\b" + _POSITION + r"\b", " ", c)  # text without titles
    prov = [m.group(1) for m in _NEIGHBOUR.finditer(no_actor)] + [m.group(1) for m in _PROVIDER.finditer(no_actor)]  # provider phrases
    no_actor = _REF_ANY.sub(" ", no_actor)  # agreement codes are not service words
    obj = _OBJECT.search(no_actor)  # 'will send surge nursing staff' -> the object of the supply verb
    head = obj.group(1) if obj else re.split(r"\b(?:from|with|provided by|supplied by|under|as mutual aid|as mutual-aid)\b", no_actor)[0].split(",")[-1]  # else the phrase just before the provider, after any condition clause
    head = " ".join(head.split()[-5:])  # a service is a short noun phrase
    service = _terms(head, _SERVICE_GENERIC) - set().union(*[_terms(p, _GENERIC) for p in prov]) if prov else _terms(head, _SERVICE_GENERIC)  # service words (not provider words)
    excl = [m.group(1) for m in _EXCLUDE.finditer(c)]  # exclusions
    v = _VALID_UNTIL.search(c)  # validity date
    until = date(int(v.group(3)), _MONTHS[v.group(2)], int(v.group(1))) if v and v.group(2) in _MONTHS else None  # parsed date or None
    return {"provider_terms": set().union(*[_terms(p, _GENERIC) for p in prov]) if prov else set(), "providers": prov, "service_terms": service, "actor": actor, "exclusions": excl, "valid_until": until, "not_in_force": bool(_HEDGE.search(c))}  # parsed clause


def agreement_coverage(pe, evaluation_date: date) -> dict:
    """Match every mutual-aid reliance to agreements (see module docstring).

    Returns {"reliances": [{..., "status": covered|unaddressed|unresolved,
    "by": agreement span or None, "why": str}], "agreements": [...]}.
    """
    clauses = []  # (sentence, clause original text, match text)
    for s in pe.sentences:  # every sentence
        for c in re.split(r";|؛|:", s.text):  # clauses (semicolons and list colons)
            if c.strip():  # non-empty
                clauses.append((s, c.strip(), normalize(c).translate(_AR_DIGITS)))  # keep both forms
    units = {u["ref"] for u in pe.units}  # annexes that exist
    agreements = []  # parsed agreements
    for s, c, m in clauses:  # find agreements
        ref = AGREEMENT_REF.search(c.translate(_AR_DIGITS))  # agreement reference
        if ref or FACETS["agreement_word"].search(m):  # an agreement is identified or named
            p = _parse_clause(m)  # parsed
            agreements.append({**p, "ref": s.ref, "clause": c, "agreement_ref": ref.group(0) if ref else None, "general_mutual_aid": bool(MUTUAL_AID.search(m)) and not p["service_terms"], "annex": [a.upper() for a in _ANNEX_REF.findall(m)]})  # record
    out = []  # reliance results
    for s, c, m in clauses:  # find reliance
        if not MUTUAL_AID.search(m):  # no mutual-aid wording
            continue  # skip
        if re.search(r"\b(?:no|not|never|without)\b[^.]{0,30}\bmutual[- ]aid\b|\bmutual[- ]aid\b[^.]{0,20}\b(?:is|are) not\b", m):  # negated reliance ('no mutual aid is expected')
            continue  # not a reliance
        p = _parse_clause(m)  # parsed reliance
        own = next((a for a in agreements if a["clause"] == c), None)  # agreement named in the same clause
        if own is not None:  # agreement in place
            if own["not_in_force"]:  # proposed / unsigned / draft
                out.append({**_rec(s, c, p), "status": "unaddressed", "by": None, "why": "the agreement named in the clause is not in force (proposed, draft or unsigned)"})  # fails
            elif own["annex"] and not set(own["annex"]) <= units and not own["agreement_ref"]:  # points to an annex that is not supplied
                out.append({**_rec(s, c, p), "status": "unresolved", "by": None, "why": f"the agreement is said to be in Annex {', '.join(own['annex'])}, which is not supplied"})  # reviewer
            else:  # identified (by reference) or named by title (anchor 2)
                out.append({**_rec(s, c, p), "status": "covered", "by": own["clause"], "why": "agreement identified in the same clause"})  # covered
            continue  # next clause
        best, why = None, "no agreement in the plan matches this provider and service"  # search the whole plan
        for a in agreements:  # every agreement elsewhere
            if not a["agreement_ref"]:  # only agreements identified by reference can cover from elsewhere
                continue  # a title alone elsewhere is not linked to this reliance
            prov_ok = bool(p["provider_terms"] & a["provider_terms"]) or (not p["provider_terms"] and a["general_mutual_aid"]) or (a["general_mutual_aid"] and not a["provider_terms"] and a["ref"] == s.ref)  # same provider; or an unspecified provider and a general agreement; or a general agreement stated in the same unit ('the agreement for this support is ...')
            serv_ok = a["general_mutual_aid"] or bool(p["service_terms"] & a["service_terms"]) or not p["service_terms"]  # same service, or a general agreement, or no specific service relied on
            excluded = any(_terms(x, _SERVICE_GENERIC) & p["service_terms"] for x in a["exclusions"])  # the agreement excludes this service
            if prov_ok and serv_ok and not excluded and not a["not_in_force"]:  # a candidate
                expired = a["valid_until"] is not None and a["valid_until"] < evaluation_date  # validity
                if best is None or (best[1] and not expired):  # prefer an unexpired agreement
                    best = (a, expired)  # keep
            elif prov_ok and excluded:  # same provider, service explicitly excluded
                why = f"the agreement {a['agreement_ref']} with this provider excludes the service relied on"  # reason
            elif prov_ok and not serv_ok:  # same provider, other service
                why = f"the agreement {a['agreement_ref']} with this provider covers a different service"  # reason
        if best is None and not p["provider_terms"] and not p["service_terms"] and any(a["agreement_ref"] and MUTUAL_AID.search(normalize(a["clause"])) for a in agreements):  # unspecified request in a plan that does hold a mutual-aid agreement
            out.append({**_rec(s, c, p), "status": "unresolved", "by": None, "why": "the request names no provider or service; the plan's mutual-aid agreement(s) may or may not cover it"})  # ambiguous: reviewer
        elif best is None:  # nothing covers it
            out.append({**_rec(s, c, p), "status": "unaddressed", "by": None, "why": why})  # 9.2 fail candidate
        elif p["service_terms"] and not best[0]["general_mutual_aid"] and not p["service_terms"] <= best[0]["service_terms"]:  # covers only part of what is relied on
            out.append({**_rec(s, c, p), "status": "unresolved", "by": best[0]["clause"], "why": f"{best[0]['agreement_ref']} covers {sorted(p['service_terms'] & best[0]['service_terms'])} but not {sorted(p['service_terms'] - best[0]['service_terms'])}"})  # partial coverage: reviewer
        elif best[1]:  # only an expired agreement covers it
            out.append({**_rec(s, c, p), "status": "unresolved", "by": best[0]["clause"], "why": f"covered only by {best[0]['agreement_ref']}, which expired on {best[0]['valid_until']}"})  # reviewer
        else:  # covered elsewhere
            out.append({**_rec(s, c, p), "status": "covered", "by": best[0]["clause"], "why": f"covered by {best[0]['agreement_ref']}"})  # covered
    return {"reliances": out, "agreements": [{k: (sorted(v) if isinstance(v, set) else (str(v) if isinstance(v, date) else v)) for k, v in a.items()} for a in agreements]}  # JSON-friendly


def _rec(s, c: str, p: dict) -> dict:
    """Reliance record with its source span and parsed parts."""
    return {"ref": s.ref, "clause": c, "sentence_start": s.start, "sentence_end": s.end, "providers": p["providers"], "provider_terms": sorted(p["provider_terms"]), "service_terms": sorted(p["service_terms"]), "actor": p["actor"]}  # JSON-friendly record


# ------------------------------------------------------------------ timing (7.4)

_T = r"([HDT])\s?([+-])\s?(\d+)"  # relative time token
_START_BEFORE_DEADLINE = re.compile(r"\b(?:from|at|starting at|begins? at|starts? at)\s+" + _T + r"\b[^.;]*?\b(?:by|no later than|within)\s+" + _T + r"\b", re.I)  # 'from H+12 ... by H+6'
_AFTER_EVENT = re.compile(r"\b(?:at|from)\s+" + _T + r"\b[^.;]*?\bafter\b[^.;]*?\b(?:at|from)\s+" + _T + r"\b", re.I)  # 'at H+2 ... after ... at H+6'


def _val(clock, sign, num) -> tuple:
    """(clock, signed offset) of a token."""
    return clock.upper(), (-1 if sign == "-" else 1) * int(num)  # comparable


def timing_constraints(pe, refs: list) -> list:
    """Explicit timing contradictions in the given units (see module docstring)."""
    out = []  # contradictions with spans
    for ref in refs:  # each unit
        for i in pe.by_ref.get(ref, []):  # each sentence
            s = pe.sentences[i]  # sentence
            t = s.text.translate(_AR_DIGITS)  # ASCII digits
            for m in _START_BEFORE_DEADLINE.finditer(t):  # start and deadline in one clause
                a, b = _val(*m.group(1, 2, 3)), _val(*m.group(4, 5, 6))  # start, deadline
                if a[0] == b[0] and a[1] > b[1]:  # starts after its own deadline
                    out.append({"kind": "start_after_deadline", "ref": ref, "start": s.start, "end": s.end, "text": s.text})  # contradiction
            for m in _AFTER_EVENT.finditer(t):  # action timed relative to a later event
                a, b = _val(*m.group(1, 2, 3)), _val(*m.group(4, 5, 6))  # action time, event time
                if a[0] == b[0] and a[1] < b[1]:  # happens before the event it follows
                    out.append({"kind": "before_the_event_it_follows", "ref": ref, "start": s.start, "end": s.end, "text": s.text})  # contradiction
    return out  # list
