"""Evidence extraction for the CPU engine (deterministic NLP, no models).

Input
    One plan record (pack schema).  The original section/annex text is never
    modified: every sentence keeps its exact character span inside its unit,
    so any quotation is an original span that `text.verify_quote` can check.
Output
    `PlanEvidence`: units, sentences (with unit ref, span, original text,
    matching text, facets, modality, cross-references and numbers) and
    plan-level statistics.
Representations (kept apart, as in text.py)
    original  - authoritative; quotes are cut from it;
    match     - `text.normalize` (NFKC, quotes/dashes, casefold, whitespace,
                Arabic diacritics/alef) plus Arabic-Indic digits -> ASCII,
                used only to detect facets;
    numbers   - exact Fractions from `checks.numbers_in` (null stays unknown).
Facets
    Regular expressions for the operational elements the rubric anchors ask
    for (position, trigger quantity, timing, inventory link, agreement
    reference, phase, hand-off, stand-down, validation evidence, ...).
    A facet is a lexical signal, not a verified fact: modality flags record
    whether the sentence is negated, hedged/conditional or only proposed, so
    keyword presence alone never counts as an operational commitment.
Failure behaviour
    Pure functions; an empty plan yields no sentences (callers treat that as
    absence, not as a zero they invent).
"""

import math  # log plan length
import re  # facet patterns
from dataclasses import dataclass, field  # typed containers

from .adapter import plan_units  # sections then annexes, original text
from .checks import AGREEMENT_REF, RES_ID, _AR_DIGITS, _SENT, numbers_in  # shared patterns (one definition of each)
from .text import normalize  # conservative matching normalisation

EVIDENCE_VERSION = "ev-9"  # bump when facet patterns or sentence splitting change

_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"  # English month names and abbreviations
_UNIT = r"(?:°\s?c|%|mm|cm|km2|km|m3/day|m3|m\b|metres?|meters?|knots?|kt\b|litres?|liters?|mw|kw|ntu|ppm|mg|vehicles?|people|persons|passengers|customers|patients|beds|cases|calls|attendances|hours?|minutes?|days?|per (?:day|hour|minute))"  # units that make a number a measurable quantity
_POSITION = r"(?:officer|manager|commander|coordinator|director(?: general)?|controller|supervisor|adviser|advisor|inspector|chair(?:man|person)?|head of [a-z]+|chief(?: executive)?|liaison|superintendent|dispatcher|engineer|captain|harbou?r ?master|matron|lead nurse|planner|administrator|spokesperson|duty [a-z]+ (?:officer|manager|director))"  # nouns that name a position (not an organisation)

FACETS = {  # facet name -> compiled pattern over the match text (casefolded, digits ASCII)
    "position": re.compile(r"\b" + _POSITION + r"\b"),  # a role held by a position
    "organisation": re.compile(r"\b(?:office|authority|company|utility|municipality|police|civil defen[cs]e|hospitals?|ministry|department|service|agency|operator|corporation|council|directorate)\b"),  # organisations (an actor that is not a position)
    "level": re.compile(r"\blevel\s?\d\b|\b(?:alert|emergency|activation) levels?\b"),  # activation levels
    "declare": re.compile(r"\bdeclar\w*|\bdecid\w*|\bapprov\w*|\bactivat\w*"),  # declaring / deciding verbs
    "quantity": re.compile(r"\d[\d,]*(?:\.\d+)?\s*" + _UNIT),  # number with a unit (measurable)
    "comparator": re.compile(r"\b(?:or more|or less|or above|or below|exceeds?|exceeding|above|below|reaches|falls?|rises?|more than|less than|at least|over|under|drops?)\b"),  # threshold wording
    "vague_trigger": re.compile(r"when (?:the )?(?:situation|circumstances|conditions|need) (?:requires?|warrants?|demands?|arises?)|as (?:required|needed|appropriate|necessary)|if (?:necessary|needed|required)|when (?:needed|necessary|required)|where (?:possible|appropriate)"),  # vague trigger wording (3.2 anchor 1)
    "timing": re.compile(r"\b[hd]\s?[+-]\s?\d+\b|\bwithin \d+ ?(?:minutes?|hours?|days?)|\bby \d{1,2}:\d{2}|\bat \d{1,2}:\d{2}|\bevery \d+ ?(?:minutes?|hours?|days?|months?)|\b(?:daily|hourly|weekly|monthly|each day|every day|each morning|each evening)\b|\b\d+ ?(?:minutes?|hours?|days?) (?:before|after|of)\b"),  # timings and rhythms
    "lead_time": re.compile(r"\bd\s?-\s?\d+\b|\b\d+ ?(?:hours?|days?) (?:before|ahead)|\bahead of\b|\bbefore (?:the )?(?:storm|event|impact|arrival|onset)"),  # pre-impact lead times
    "phase": re.compile(r"\bphase\s?\d|\b(?:pre-impact|onset|peak|protracted|recovery|forecast|watch|impact|clearance|restoration|reopening|sustained)\b"),  # response phases
    "protracted": re.compile(r"\bprotracted|\bprolonged|\bsustained|\blasts? (?:more|longer) than|\bbeyond \d+ ?(?:hours|days)"),  # protracted phase
    "duration": re.compile(r"\b(?:lasting|lasts?|up to|for up to|usually|normally|first) \d+|\b\d+ (?:to|-) \d+ (?:hours|days)|\b\d+ ?(?:hours?|days?) (?:after|before)"),  # phase durations
    "transition": re.compile(r"\b(?:until|ends? when|begins? when|starts? when|moves? to|becomes?|marks?|transition)\b"),  # phase transition markers
    "resource_ref": re.compile(r"\bres-\d{4}\b"),  # inventory record citation
    "need": re.compile(r"\bneed\w*|\brequire\w*|\bideal\b"),  # stated need
    "available": re.compile(r"\bavailab\w*|\bheld\b|\bin stock\b"),  # stated availability
    "shortfall": re.compile(r"\bshortfall|\bshort of\b|\bgap\b|\bmissing\b|\bdeficit"),  # declared shortfall
    "closing_action": re.compile(r"\bwill (?:hire|train|buy|procure|purchase|request|borrow|lease|rent|recruit|install|order)|\b(?:hires?|procures?|purchases?|requests?|leases?) \d"),  # action that closes a gap
    "verified": re.compile(r"\bverified\b|\bchecked\b|\bconfirmed\b|\breconciled\b"),  # verification wording
    "agreement_ref": AGREEMENT_REF,  # agreement-style reference (case-sensitive pattern, applied to original text)
    "agreement_word": re.compile(r"\b(?:agreements?|memorand\w*|mou|contracts?|arrangements?|framework)\b"),  # agreement vocabulary
    "valid_until": re.compile(r"\bvalid (?:until|to|through)\b|\bexpir\w*"),  # validity / expiry of an agreement or plan
    "date": re.compile(r"\b\d{1,2} " + _MONTH + r"\w* \d{4}\b|\b" + _MONTH + r"\w* \d{4}\b|\b\d{4}-\d{2}-\d{2}\b"),  # explicit date
    "validated": re.compile(r"\bvalidated\b|\btested\b|\bconfirmed in\b|\brehearsed\b|\bexercise [a-z]{2,} [a-z]{2,}|\bin (?:the )?exercise\b|\bevent of \w+ \d{4}|\bdrill\b|\baudit\w*|\bafter-action|\blessons? (?:learned|identified)"),  # evidence from an exercise, event or audit
    "legal": re.compile(r"\b(?:regulation|law|decree|act|resolution|order|decision|circular)\s+no\.?\s*\d+|\barticle\s+\d+|\bno\.\s*\d+ of \d{4}"),  # numbered legal instrument / article
    "legal_review": re.compile(r"\blegal (?:adviser|advisor|review|counsel)\w*|\breviewed (?:these|the) instruments?"),  # dated legal review
    "standard": re.compile(r"\bstandards?\b"),  # standards
    "edition": re.compile(r"\bedition\b|\b(?:version|issue) \d{4}\b"),  # edition of a standard
    "binds": re.compile(r"\bbind\w*|\bapplies to\b|\bcomplian\w*"),  # who a standard binds
    "delegate": re.compile(r"\bdelegat\w*"),  # delegation of powers
    "signed": re.compile(r"\bsigned\b|\binstrument (?:no|number)|\bdelegation (?:instrument|letter|no)|\bin writing\b|\bwritten (?:agreement|mandate|confirmation)|\bmandate\b"),  # written / signed instrument
    "area": re.compile(r"\bkm2\b|\bkm²|\bdistricts?\b|\barea\b|\bkm\b"),  # area of the scope
    "population": re.compile(r"\bpopulation\b|\bresidents\b|\bpeople\b|\bvehicles\b|\bpassengers\b|\bworkers\b|\bpatients\b|\bvisitors\b"),  # population of the scope
    "time_frame": re.compile(r"\btime ?frame\b|\bfrom the first\b|\buntil \d+ hours\b|\bbetween (?:may|june|april|march|october|november)"),  # time frame of the scope
    "source_census": re.compile(r"\bcensus\b|\bregister\b|\bsurvey\b|\bmap\b|\bstatistics\b|\bsourced?\b"),  # sourced figures
    "assumption": re.compile(r"\bassum\w*|^\([a-z]\)|\s\([a-z]\)\s"),  # stated assumptions / enumerated items
    "tested_marker": re.compile(r"\buntested\b|\btested\b"),  # assumption marked tested/untested
    "risk_ref": re.compile(r"\brsk-[a-z]+-\d{3}\b|\brisk register\b|\bregistered risk\b"),  # risk register citation
    "rating": re.compile(r"\brated (?:very )?(?:high|medium|low|moderate|extreme)\b|\brisk rating\b|\brating\b"),  # risk rating
    "tolerable": re.compile(r"\btolerab\w*|\btolerance\b|\bno more than\b|\bmaximum (?:outage|interruption|closure)"),  # tolerable disruption
    "risk_assessment": re.compile(r"\brisk assessment\b|\bassessed on\b"),  # dated risk assessment
    "knockon": re.compile(r"\bknock-on|\bcascad\w*|\bcompound\w*|\bsecondary hazards?|\bdependenc\w*"),  # knock-on hazards
    "dependency_source": re.compile(r"\bdependency analysis\b|\btaken from\b|\bdrawn from\b"),  # sourced dependency
    "activates": re.compile(r"\bactivates?\b|\bopens?\b|\bbrings?\b|\bputs?\b|\bmobilis\w*|\bstands? up\b"),  # what a level activates
    "common_scale": re.compile(r"\bcommon (?:activation )?scale\b|\baligned with\b|\bcity(?:'s)? (?:common|standard) (?:activation )?(?:scale|levels)"),  # common activation scale
    "alternate": re.compile(r"\bdeput\w*|\balternates?\b|\bstand-in\b|\bsecond in command\b"),  # deputies / alternates
    "org_chart": re.compile(r"\borgani[sz]ation chart\b|\borg chart\b"),  # organisation chart
    "roster": re.compile(r"\bon-call roster\b|\broster\b|\bsecond alternate\b"),  # roster
    "channel": re.compile(r"\bsms\b|\bradio\b|\bsatellite\b|\btelephone\b|\bphone\b|\be-?mail\b|\bcrisis information system\b|\bsocial media\b|\btelevision\b|\bwebsite\b|\bapp\b|\bsirens?\b|\bmessage signs?\b|\bcell broadcast\b|\bvhf\b|\bpager\b|\bhotline\b|\bloudspeakers?\b"),  # communication channels
    "backup": re.compile(r"\bbackup\b|\bback-up\b|\bsecondary channel\b|\balternative channel\b|\bfallback\b"),  # backup channel
    "recipients": re.compile(r"\bto (?:the|all|every|both)\b|\bnotif\w*|\binform\w*|\bsends?\b"),  # who is told
    "national": re.compile(r"\bnational\b"),  # national level
    "escalate": re.compile(r"\bescalat\w*|\bnotif\w* the national|\brequests? national"),  # escalation
    "liaison": re.compile(r"\bliaison\b|\bcontact point\b|\bduty desk\b|\blink\b"),  # liaison / contact point
    "report_rhythm": re.compile(r"\bsituation reports?\b|\bsitreps?\b|\breports? (?:every|each|by|daily|at)\b"),  # reporting rhythm
    "lead": re.compile(r"\blead entity\b|\bleads?\b|\bin command\b|\bcommand\b"),  # lead entity
    "commit": re.compile(r"\bcommits?\b|\bcommitted\b|\bdeploy\w*|\brelease\w*"),  # committing resources
    "limit": re.compile(r"\baed ?\d|\blimit\w*|\bup to \d|\bmillion\b"),  # spending / resource limits
    "procurement": re.compile(r"\bprocure\w*|\bpurchas\w*|\bspending\b|\bfund\w*|\bbudget\w*|\bfinanc\w*"),  # finance and procurement
    "coordination": re.compile(r"\bmeeting\b|\bcoordinat\w*|\bchairs?\b|\battended by\b|\bcall at\b|\bforum\b|\bcell\b"),  # coordination point
    "terms_of_ref": re.compile(r"\bterms of reference\b"),  # forum terms of reference
    "warning": re.compile(r"\bwarnings?\b|\balerts?\b|\bmedia lines?\b|\bpre-scripted\b|\bmessages?\b|\badvice\b"),  # public warning
    "media_lines": re.compile(r"\bpre-scripted\b|\bmedia lines?\b|\btemplate messages?\b|\"[^\"]{12,}\""),  # pre-scripted wording
    "vulnerable": re.compile(r"\bvulnerable\b|\baged over\b|\belderly\b|\bolder\b|\bdisab\w*|\bhome-care\b|\bcare homes?\b|\basthma\b|\bchronic\b|\bpregnant\b|\bchildren\b|\bschools?\b|\boutdoor workers\b|\bnon-arabic\b|\btourists?\b|\bvisitors\b|\blive alone\b"),  # vulnerable groups
    "languages": re.compile(r"\burdu\b|\bhindi\b|\bmalayalam\b|\btagalog\b|\bbengali\b|\bpersian\b|\bfarsi\b|\bchinese\b|\bfrench\b|\brussian\b|\btamil\b|\bsign language\b"),  # non-Arabic/English languages
    "records": re.compile(r"\blogs?\b|\brecords?\b|\bretain\w*|\bretention\b|\barchiv\w*"),  # record keeping
    "retention": re.compile(r"\bkept for \d+|\bretained for\b|\bretention\b|\bfor \d+ years\b"),  # retention period
    "system": re.compile(r"\bsystem\b|\bdatabase\b|\bregister\b|\bplatform\b"),  # where records are kept
    "template": re.compile(r"\btemplates?\b|\bforms?\b"),  # record templates
    "handoff": re.compile(r"\bhand(?:s|ed)?[- ]?(?:off|over)\b|\bhandover\b|\btransfer\w* (?:to|command|control)|\bpasses? (?:to|control)|\btakes? over\b"),  # hand-offs
    "decision_point": re.compile(r"\bdecision points?\b|\bdecides?\b|\bdecision\b|\brecommends?\b"),  # decision points
    "sequence": re.compile(r"\bfirst\b|\bthen\b|\bin this order\b|\bfollowed by\b|\bnext\b|\bsequence\b|\blast\b"),  # ordering words
    "standdown": re.compile(r"\bstand[- ]?down\b|\bdemobilis\w*|\bdemobiliz\w*|\bdeactivat\w*|\bclose in this order\b"),  # stand-down
    "post_review": re.compile(r"\bdebrief\w*|\bpost-event review\b|\bafter-action review\b|\breview within\b|\blessons\b"),  # post-event review
    "continuity": re.compile(r"\bcontinuity\b|\bcritical services?\b|\brecovery time\b|\brestor\w*|\bresum\w*|\bpriorit\w*"),  # continuity and recovery
    "facility_plan": re.compile(r"\bpln-[a-z]+-\d{3}\b|\bfacility plans?\b|\bown (?:emergency )?plans?\b"),  # facility plans relied on
    "facility_id": re.compile(r"\bast-\d{4}\b"),  # facility record ID
    "score_check": re.compile(r"\bcurrent score\b|\bscore records?\b|\bfacility scores?\b|\bscores? (?:was|were) checked\b|\bband\b"),  # facility score check
    "below_band": re.compile(r"\bbelow (?:its |the )?(?:band|threshold)\b|\bfalls? below (?:its|the) band\b"),  # action if a score falls below band
    "owner": re.compile(r"\bowner\w*\b"),  # plan owner
    "keep_current": re.compile(r"\bkeeps? (?:the plan|it) current\b|\bupdates?\b|\bmaintains? the plan\b|\bkeeping the plan current\b"),  # owner duties
    "acceptance": re.compile(r"\baccepted (?:ownership|the role)\b|\bacceptance\b"),  # acceptance recorded
    "expiry": re.compile(r"\bexpir\w*|\bvalid until\b"),  # plan expiry
    "review_trigger": re.compile(r"\breview\w* (?:earlier )?(?:after|following|when)\b|\bafter (?:any|each|every) (?:activation|exercise|level)|\bafter a change\b"),  # review triggers
    "review_log": re.compile(r"\breview log\b|\blast (?:scheduled )?review\b"),  # review log
    "distribution": re.compile(r"\bdistribution list\b|\bdistribution by position\b|\bdistribution of (?:the|this) plan\b|\bplan distribution\b|\bcontrolled copies\b|\bcopies (?:go|are sent|are issued) to\b|\bcirculated to\b|\bissued to (?:the following|these) positions\b"),  # distribution LIST of the plan (not the logistics sense, e.g. 'distribution of bottled water')
    "version": re.compile(r"\bversion (?:history|table|control)\b|\b\d\.\d \(\d|\bversion \d"),  # version control
    "acknowledged": re.compile(r"\backnowledg\w*|\breceipt\b"),  # receipt acknowledged
    "authoritative": re.compile(r"\bauthoritative\b|\bprevails\b"),  # authoritative language version
    "consistency_check": re.compile(r"\bconsistency check\b|\bcheck\w* that the arabic and english\b|\bversions agree\b"),  # bilingual check
    "training": re.compile(r"\btraining\b|\bexercises?\b|\bdrills?\b|\btabletop\b"),  # training and exercises
    "schedule": re.compile(r"\beach (?:year|january|february|march|april|may|june|july|august|september|october|november|december|quarter)\b|\bannual\w*|\bevery \d+ months\b|\bplanned for\b|\bnext (?:tabletop|exercise|drill)\b|\bquarterly\b|\btwice a year\b|\bonce a year\b|\bheld in \w+ \d{4}"),  # exercise schedule
    "findings": re.compile(r"\bfindings?\b|\bactions? taken\b|\blessons\b|\bfound that\b|\bshowed that\b"),  # exercise findings
    "hedge": re.compile(r"\bto be (?:confirmed|agreed|determined|developed|identified|decided|arranged|defined)\b|\bwill be (?:developed|agreed|confirmed|identified|addressed|arranged|decided|considered|informed|defined|prepared|reviewed later)\b|\btbc\b|\btbd\b|\bunder discussion\b|\bbeing (?:negotiated|drafted|developed|prepared)\b|\bdraft\b|\bproposed\b|\bintends? to\b|\bin principle\b|\bpending\b|\bnot yet\b|\bin general terms\b|\bas (?:required|needed|appropriate|necessary)\b|\bwhen (?:the )?situation requires\b|\bif needed\b|\bwhere possible\b|\bwill coordinate\b|\bwill be kept informed\b|\bgenerally\b|\busually\b"),  # hedged / proposed / unconfirmed wording
    "modal": re.compile(r"\b(?:may|might|could|should)\b"),  # modal verbs (also used for permissions, so kept separate from hedge)
    "negation": re.compile(r"\b(?:no|not|none|never|without|nor|lacks?|cannot|unavailable|absent)\b"),  # negation words
}

_THRESHOLD = re.compile(r"(?:or more|or less|or above|or below|exceeds?|exceeding|above|below|reaches|more than|less than|at least|over|under|rises? (?:to|above)|falls? (?:to|below)|drops? (?:to|below))\s+(?:\w+\s+){0,3}?\d|\d[\d,.]*\s*(?:\S+\s+){0,3}?(?:or more|or less|or above|or below)")  # comparator within a few words of a number
_DECLARED_BY_POSITION = re.compile(r"\bdeclar\w* by (?:the )?(?:[\w'-]+ ){0,8}?" + _POSITION + r"\b|\b" + _POSITION + r" (?:[\w'-]+ ){0,3}?(?:declares|decides|activates)\b")  # a position declares a level
_DECLARED_BY = re.compile(r"\bdeclar\w* by\b|\b(?:office|authority|company|utility|municipality|police|ministry|department|centre) (?:declares|decides|activates)\b")  # some actor declares
_NAMED_EXERCISE = re.compile(r"\b[Ee]xercise [A-Z]{2,}(?: [A-Z0-9]{2,})*\b|\b(?:event|incident|flood|storm|outage) of (?:\d{1,2} )?[A-Z][a-z]+ \d{4}\b")  # 'exercise HOT SAND 2026', 'heat event of July 2025'
_QUALITATIVE = re.compile(r"\b(?:when|if|once|on)\s+(?!the situation\b|circumstances\b|needed\b|necessary\b|required\b|appropriate\b|requested\b|asked\b)(?:the |a |an |any )?[a-z-]+(?: [a-z-]+){0,8} (?:is|are|has|have|reports?|confirms?|declares?|issues?|occurs?|closes?|fails?|stops?|forms?|arrives?|exceeds?|reaches?|becomes?|begins?)\b")  # 'when the meteorological service issues a warning', 'if the plant reports a fault'
_HEADING_RX = {"distribution": re.compile(r"\bdistribution\b"), "version": re.compile(r"\bversions?\b"), "training": re.compile(r"\btraining\b|\bexercises?\b")}  # in a plan's own headings these words name document-control / training sections
_WEAK_FACETS = frozenset({"available", "modal", "negation", "comparator", "recipients", "sequence", "activates", "national", "lead", "liaison", "system", "template", "need"})  # facets that common non-operational sentences trigger on their own
_LEADING_TIMING = re.compile(r"^\s*(?:at|by|from|on|after|before|within|until)?\s*([HDT])\s?([+-])\s?(\d+)\b", re.I)  # a sentence that opens with H+n / D-n / T-n
_NEG_IDIOM = re.compile(r"\bno (?:more|later|less|longer) than\b|\bno shortfall\b|\bno interruption\b|\bnot (?:more|less|later) than\b|\bnever to\b")  # negation words that do not negate the commitment
_XREF = re.compile(r"\bsections?\s+(\d+(?:\.\d+)?)|\bannex\s+([a-d])\b")  # cross-references to other units


@dataclass
class Sentence:
    """One sentence of one unit, with its original span and lexical facts."""

    idx: int  # position in the plan's sentence list (document order)
    ref: str  # unit ref ('3.1', 'B')
    unit_order: int  # unit position in the document
    heading: str  # unit heading (original)
    start: int  # start offset in the unit's original text
    end: int  # end offset (exclusive)
    text: str  # original text (exact span)
    match: str  # normalised text for facet detection
    facets: frozenset  # facet names detected
    negated: bool  # contains a negation that is not a fixed idiom
    hedged: bool  # contains hedged / proposed / vague wording
    xrefs: tuple  # referenced unit refs
    numbers: frozenset  # exact numbers written with digits
    kind: str = "substantive"  # cpu-0.7 evidence eligibility: 'substantive' | 'term_or_definition' | 'contents' (sentence_kind)


@dataclass
class PlanEvidence:
    """All sentences of one plan plus plan-level statistics."""

    plan_id: str  # join key only (never a feature)
    version: str  # join key only
    language: str  # 'en' or 'ar'
    units: list  # adapter.plan_units output (original text)
    sentences: list  # [Sentence] in document order
    by_ref: dict = field(default_factory=dict)  # unit ref -> [sentence idx]
    stats: dict = field(default_factory=dict)  # plan-level statistics
    heading_facets: dict = field(default_factory=dict)  # unit ref -> facets its heading names (region-level evidence only)


_TERM_LIST = re.compile(r"\b(?:terms?|words?|expressions?|phrases?|abbreviations?|acronyms?)\s+(?:such as|like|including)\b|\bglossary\b")  # sentences that list or point to vocabulary (a cross-reference such as "listed in Annex B" is NOT vocabulary)
_DEFINITION = re.compile(r"^(?:in this plan,?\s+)?(?:the (?:term|word|phrase)\s+)?(?:an?\s+|the\s+)?[\"'\u201c\u2018]?[a-z][\w /-]{0,50}?[\"'\u201d\u2019]?\s+(?:means|refers to|is defined as|denotes)\b|^an?\s+[a-z][\w -]{0,40}?\s+is\s+an?\s+(?:study|process|method|assessment|review|term|document|analysis)\b")  # 'X means ...', 'A dependency analysis is a study of ...'
_CONTENTS_UNIT = re.compile(r"^(?:table of\s+)?contents$|^index$")  # contents pages are never evidence
_REFERENCE_UNIT = re.compile(r"\bglossary\b|\bdefinitions\b|\babbreviations\b|\bterminology\b")  # vocabulary units
_OPERATIONAL = frozenset({"date", "timing", "trigger_quant", "agreement_ref", "resource_ref", "declarer_position"})  # facets that make a definition operational


def sentence_kind(original: str, match: str, facets: frozenset, heading: str) -> str:
    """Evidence eligibility of one sentence (cpu-0.7; a lexical heuristic, not a record check).

    'contents'            - a row of a contents page or index: never evidence.
    'term_or_definition'  - a glossary entry, a vocabulary list ('terms such as
                            ...') or a general definition ('X means ...') that
                            states nothing plan-specific.  It may help retrieval
                            but cannot satisfy an operational requirement.
    'substantive'         - everything else.  A definition that carries
                            operational content (digits, a date, a timing, a
                            measurable trigger, an agreement or inventory ID, a
                            position that declares) stays substantive:
                            'In this plan, Level 2 means rainfall above 50 mm in
                            3 hours' sets a real trigger.
    Hedged or negated sentences are NOT reclassified here; the features
    treat them as before (and cpu-0.7 anchor-4 gating ignores them).
    """
    if _CONTENTS_UNIT.search(normalize(heading).strip()):  # contents page or index
        return "contents"  # never evidence
    if numbers_in(original) or facets & _OPERATIONAL:  # operational content present
        return "substantive"  # an operational definition stays evidence
    if _REFERENCE_UNIT.search(normalize(heading)) or _TERM_LIST.search(match) or _DEFINITION.search(match):  # vocabulary unit, term list or general definition
        return "term_or_definition"  # retrieval aid only
    return "substantive"  # ordinary plan text


def sentence_spans(text: str) -> list:
    """[(start, end)] spans of the sentences in `text` (whitespace trimmed).

    Uses the same boundary rule as checks.sentences, but keeps offsets.
    """
    spans, start = [], 0  # output and current sentence start
    for m in _SENT.finditer(text):  # each boundary (whitespace after . ! ?)
        spans.append((start, m.start()))  # sentence ends before the whitespace
        start = m.end()  # next sentence starts after it
    spans.append((start, len(text)))  # last sentence
    out = []  # trimmed spans
    for a, b in spans:  # trim surrounding whitespace without moving into the text
        while a < b and text[a].isspace():  # leading spaces
            a += 1  # skip
        while b > a and text[b - 1].isspace():  # trailing spaces
            b -= 1  # skip
        if b > a:  # keep non-empty sentences only
            out.append((a, b))  # exact span
    return out  # list of spans


def detect(original: str) -> tuple:
    """(match_text, facets, negated, hedged, xrefs) for one sentence."""
    m = normalize(original).translate(_AR_DIGITS)  # matching text: normalised, ASCII digits
    facets = {name for name, rx in FACETS.items() if name != "agreement_ref" and rx.search(m)}  # lower-case facets on the match text
    if AGREEMENT_REF.search(original.translate(_AR_DIGITS)):  # agreement IDs are upper-case codes: search the original (digit forms unified)
        facets.add("agreement_ref")  # agreement reference present
    if RES_ID.search(original.translate(_AR_DIGITS)):  # inventory IDs (upper-case in plans)
        facets.add("resource_ref")  # inventory link present
    negated = bool(FACETS["negation"].search(_NEG_IDIOM.sub(" ", m)))  # negation after removing idioms such as 'no more than'
    hedged = "hedge" in facets or "vague_trigger" in facets  # hedged or vague wording
    if "comparator" in facets and _THRESHOLD.search(m):  # a comparator next to a number: a measurable threshold
        facets.add("trigger_quant")  # derived facet: quantified trigger
    elif "level" in facets and "vague_trigger" not in facets and _QUALITATIVE.search(m):  # a level tied to a stated (non-numeric) condition
        facets.add("qualitative_trigger")  # derived facet: qualitative trigger (3.2 anchor 2, not the vague anchor 1)
    if "validated" in facets and ("date" in facets or _NAMED_EXERCISE.search(original)):  # validation tied to a dated or named event
        facets.add("validated_ev")  # derived facet: evidenced validation (a bare keyword is not evidence)
    if _DECLARED_BY_POSITION.search(m):  # 'declared by the ... Officer' / 'the ... Manager declares'
        facets.add("declarer_position")  # derived facet: a position declares
    elif _DECLARED_BY.search(m):  # declared by someone that is not a position
        facets.add("declarer_org")  # derived facet: an organisation declares
    xrefs = tuple(sorted({(g1 or g2.upper()) for g1, g2 in _XREF.findall(m)}))  # referenced sections/annexes
    return m, frozenset(facets), negated, hedged, xrefs  # sentence facts


def extract(plan: dict) -> PlanEvidence:
    """Build the evidence index for one plan record (original text untouched)."""
    units = plan_units(plan)  # sections then annexes
    sents, by_ref = [], {}  # sentence list and per-unit index
    for u in units:  # every unit in document order
        for a, b in sentence_spans(u["text"]):  # every sentence span
            orig = u["text"][a:b]  # exact original text
            m, facets, neg, hedged, xrefs = detect(orig)  # lexical facts
            s = Sentence(len(sents), u["ref"], u["order"], u["heading"], a, b, orig, m, facets, neg, hedged, tuple(x for x in xrefs if x != u["ref"]), frozenset(numbers_in(orig)), sentence_kind(orig, m, facets, u["heading"]))  # sentence record (kind: cpu-0.7 eligibility, read only by the eligibility mode)
            by_ref.setdefault(u["ref"], []).append(s.idx)  # index by unit
            sents.append(s)  # keep document order
    ops = [s for s in sents if s.facets - _WEAK_FACETS] or sents  # sentences with at least one substantive facet: administrative boilerplate does not dilute the rates, hedged plan text still counts
    n = max(len(ops), 1)  # avoid division by zero
    words = sum(len(s.text.split()) for s in ops)  # operational length in words
    stats = {  # plan-level statistics (shared across criteria), over operational sentences only
        "n_sentences": len(sents),  # size (all sentences; not a feature)
        "log_words": math.log1p(words),  # operational length (log scale)
        "validated_rate": sum("validated_ev" in s.facets for s in ops) / n,  # share citing a dated or named exercise/event
        "date_rate": sum("date" in s.facets for s in ops) / n,  # share of dated sentences
        "hedge_rate": sum(s.hedged for s in ops) / n,  # share of hedged sentences
        "timing_rate": sum("timing" in s.facets for s in ops) / n,  # share of sentences with timings
        "position_share": _position_share(sents),  # positions vs organisation-only actors
        "res_citations": sum("resource_ref" in s.facets for s in sents),  # sentences citing inventory
        "n_annexes": sum(1 for u in units if u["ref"].isalpha()),  # annex count
    }
    pe = PlanEvidence(plan["plan_id"], plan["version"], plan["language"], units, sents, by_ref, stats)  # evidence index
    pe.heading_facets = {u["ref"]: (detect(u["heading"])[1] | {f for f, rx in _HEADING_RX.items() if rx.search(normalize(u["heading"]))}) if by_ref.get(u["ref"]) else frozenset() for u in units}  # facets named by headings of NON-EMPTY units ('Distribution and versions'): region-level evidence only, never quoted
    return pe  # evidence index


def sequence_violations(pe: PlanEvidence, refs: list) -> list:
    """7.4 check: timings that OPEN a sentence ('At H+0 ...', 'By H+6 ...',
    'From D-3 ...') running backwards within a unit, in document order.
    Mid-sentence deadlines ('... open 60 beds by H+12') are ignored, because
    a deadline after a start time is not a broken sequence.
    Returns [(ref, earlier, later)]; empty when consistent or unknown.
    """
    out = []  # violations
    for ref in refs:  # each phase unit (each restarts the clock)
        last = {}  # clock letter -> (value, token)
        for i in pe.by_ref.get(ref, []):  # sentences in document order
            m = _LEADING_TIMING.match(pe.sentences[i].text.translate(_AR_DIGITS))  # timing at the start of the sentence
            if not m:  # sentence does not open with a timing
                continue  # skip
            clock, sign, num = m.group(1).upper(), m.group(2), int(m.group(3))  # e.g. ('H', '+', 6)
            v = -num if sign == "-" else num  # signed offset
            if clock in last and v < last[clock][0]:  # earlier than the previous step
                out.append((ref, last[clock][1], f"{clock}{sign}{num}"))  # record
            last[clock] = (v, f"{clock}{sign}{num}")  # latest step
    return out  # list


def _position_share(sents: list) -> float:
    """Share of actor sentences that name a position (4.3 signal; 0..1).

    An actor sentence names a position or an organisation.  Sentences naming
    only organisations lower the share; none at all gives 0.5 (unknown).
    """
    actor = [s for s in sents if "position" in s.facets or "organisation" in s.facets]  # sentences with any actor
    if not actor:  # nothing to measure
        return 0.5  # neutral: unknown, not zero
    return sum("position" in s.facets for s in actor) / len(actor)  # share with a position


HAZARDS = {  # hazard class -> pattern (2.1 scenario consistency); generic lexicon, not tuned per plan
    "heat": re.compile(r"\bheat\w*|\btemperatures?\b|°\s?c\b|\bheatwave"),  # extreme heat
    "flood": re.compile(r"\bflood\w*|\brain\w*|\bwadi\b|\bstorm surge\b|\bstanding water\b|\bunderpass\w*|\binundat\w*|\bmm of\b"),  # flooding / rain
    "dust": re.compile(r"\bdust\w*|\bsandstorms?\b|\bsand storms?\b|\bairborne\b"),  # dust / sand storm
    "fog": re.compile(r"\bfog\w*|\bmist\b"),  # fog
    "wind": re.compile(r"\bwinds?\b|\bgales?\b|\bwaves?\b|\bcyclones?\b|\bswell\b|\bknots\b"),  # wind / sea state
    "oil": re.compile(r"\boil\b|\bspill\w*|\bslicks?\b"),  # oil spill
    "power": re.compile(r"\bpower\b|\bgrid\b|\boutages?\b|\bblackouts?\b|\belectricity\b"),  # power failure
    "water": re.compile(r"\bdesalination\b|\bwater supply\b|\bwater production\b|\bshortage of water\b"),  # water supply failure
    "health": re.compile(r"\bepidemic\w*|\boutbreak\w*|\binfect\w*|\bdisease\w*|\bpandemic\w*|\bcases\b"),  # disease
    "chemical": re.compile(r"\bchemical\w*|\bhazmat\b|\btoxic\b|\bgas release\b"),  # chemical release
    "seismic": re.compile(r"\bearthquakes?\b|\bseismic\b|\btremors?\b"),  # earthquake
    "telecom": re.compile(r"\btelecom\w*|\bnetwork outage\b|\bcyber\w*|\bmobile network\b"),  # telecoms
    "fuel": re.compile(r"\bfuel\w*|\bpetrol\b|\bdiesel\b"),  # fuel supply
}


def hazard_classes(text: str) -> dict:
    """Counts of each hazard class in a text (match normalisation)."""
    m = normalize(text)  # matching text
    return {h: len(rx.findall(m)) for h, rx in HAZARDS.items() if rx.search(m)}  # class -> count (only present ones)


_CLAUSE_BREAK = re.compile(r"[;:]|,?\s*\b(?:but|however|whereas|while|yet|although|though|except that)\b")  # clause boundaries: semicolons, colons and contrast words
_NOT_ONLY = re.compile(r"\bnot\s+only\b|\bnot\s+just\b|\bnot\s+merely\b")  # additive 'not only X but also Y' is coverage, not denial
_EXCL_AFTER = re.compile(r"^[^.]{0,40}?\b(?:(?:is|are|was|were|will be)\s+not\s+(?:\w+\s+)?(?:addressed|covered|included|considered|treated|dealt with|handled|part of|within|in scope)|(?:is|are|was|were|will be)\s+(?:excluded|out of scope|outside)|falls?\s+outside|lies?\s+outside|(?:do|does)\s+not\s+(?:fall|come)\s+(?:within|under)|(?:do|does)\s+not\s+form\s+part|not\s+covered|excluded)\b")  # an exclusion stated AFTER the hazard ('Flooding is not addressed by this plan', 'Flooding falls outside this plan's scope', 'Industrial fires are excluded')
_EXCL_BEFORE = re.compile(r"\b(?:exclud\w*|except(?:\s+for)?|other than|apart from|rather than)\s+(?:\w+\s+){0,3}$")  # an exclusion stated BEFORE the hazard ('This plan excludes flooding')
_COVERAGE_WORD = re.compile(r"\baddress\w*|\bcover\w*|\binclud\w*|\bscope\b|\bappl(?:y|ies)\b|\bhandl\w*|\bdeal\w* with\b|\bwithin\b")  # wording about what the plan covers
_NEG_WORD = re.compile(r"\b(?:no|not|none|never|without|nor|neither|cannot)\b")  # negation words


def _hazard_coverage(text: str) -> tuple:
    """({class: covered count}, uncertain) for one sentence (cpu-1.2.1).

    Each hazard mention is judged inside its own clause (clauses end at ; : and
    at contrast words such as 'but', 'however', 'whereas').  A mention is NOT
    coverage when the clause excludes it: a negation directly governing it
    ('does not address flooding', 'but not industrial fires'; the cpu-1.0
    clause-bounded scope rule), an exclusion word before it ('excludes
    flooding'), or an exclusion stated after it ('Flooding is not addressed by
    this plan', 'Flooding falls outside this plan's scope', 'Industrial fires
    are excluded').  Coordinated hazards share a predicate ('Flooding and dust
    storms are not covered').  'Not only X but also Y' covers both;
    'Flooding does not prevent activation of this plan' still covers flooding
    (the negation is not about coverage).  A clause that keeps a hazard but
    also holds a negation together with coverage wording that matched no rule
    is reported as uncertain: it is counted as covered (never a deterministic
    mismatch) and the reviewer is told."""
    from .features import _NUMBER_ABBREV, _denied  # lazy import (features imports this module)

    m = _NUMBER_ABBREV.sub(" ", normalize(text))  # matching text ('No. 4' is not a negation)
    m = _NOT_ONLY.sub(lambda x: " " * len(x.group(0)), m)  # 'not only' is additive (same length: offsets kept)
    bounds = [0] + [x.start() for x in _CLAUSE_BREAK.finditer(m)] + [len(m)]  # clause starts
    mentions = sorted((mm.start(), mm.end(), h) for h, rx in HAZARDS.items() for mm in rx.finditer(m))  # every hazard mention in order
    out, uncertain = {}, False  # results
    for i, (a, b, h) in enumerate(mentions):  # each mention
        cs = max(x for x in bounds if x <= a)  # its clause start
        ce = min(x for x in bounds if x > a) if any(x > a for x in bounds) else len(m)  # its clause end
        end = b  # end of the coordinated group this mention belongs to
        for a2, b2, _ in mentions[i + 1:]:  # later mentions in the same clause
            if a2 >= ce or not re.fullmatch(r"\s*,?\s*(?:and|or|&)\s+(?:\w+\s+){0,2}|\s*,\s*(?:\w+\s+){0,2}", m[end:a2]):  # not a plain coordination ('X and Y', 'X, Y'; a verb between them ends the group)
                break  # group ends
            end = b2  # extend the group ('flooding and dust storms')
        nxt = next((a2 for a2, _, _ in mentions if a2 > end and a2 < ce), ce)  # text after the group up to the next hazard or the clause end
        prefix, after = m[cs:a], m[end:nxt]  # the clause around this mention
        excluded = _denied(prefix) or bool(_EXCL_BEFORE.search(prefix)) or bool(_EXCL_AFTER.search(after))  # governed by an exclusion
        if excluded:  # not coverage
            continue  # next mention
        out[h] = out.get(h, 0) + 1  # covered
        clause = m[cs:ce]  # whole clause
        if _NEG_WORD.search(clause) and _COVERAGE_WORD.search(clause):  # negation and coverage wording that no rule resolved
            uncertain = True  # reviewer decides
    return out, uncertain  # counts and flag


def _affirmed_classes(text: str) -> dict:
    """Hazard-class counts of the mentions the sentence covers (see _hazard_coverage)."""
    return _hazard_coverage(text)[0]  # counts only


def scenario_consistency(plan: dict, pe: PlanEvidence, scoped: bool = False) -> dict:
    """2.1 heuristic: does the scenario text describe the registered hazard?

    Registered hazard = hazard classes in the plan title and in sentences that
    cite the registered risk.  Scenario = purpose/scope/scenario units,
    excluding those citing sentences.  Returns the share of scenario hazard
    mentions that belong to a registered class (None when undecidable).
    A lexical heuristic, never a verified fact.

    scoped (cpu-1.2, 'heading_a3' mode): (a) a denied hazard mention counts for
    nothing (_affirmed_classes); (b) the registered-risk sentence is the one
    citing the plan record's own `risk_id` when the prose cites it (the only
    authoritative scenario metadata in the pack), else the earlier rule; (c)
    when the title and the registered-risk sentence name DIFFERENT hazard
    classes, 'metadata_conflict' is reported for the reviewer.  It never
    becomes a fail and never changes the share.
    """
    cls = _affirmed_classes if scoped else hazard_classes  # cpu-1.2: denied mentions excluded
    rid = (plan.get("risk_id") or "").lower()  # authoritative metadata (ID only; the pack holds no risk-register records)
    reg_sents = [s for s in pe.sentences if re.search(r"regist", s.match) and ("risk" in s.match)]  # sentences that state the registered risk
    if scoped and rid:  # prefer the sentence citing the plan's own risk ID
        cited = [s for s in pe.sentences if rid in s.match]  # sentences naming RSK-...
        reg_sents = cited + [s for s in reg_sents if s not in cited]  # cited first
    title_cls, risk_cls = set(cls(plan.get("title_en") or "")), {h for s in reg_sents[:1] for h in cls(s.text)}  # the two metadata sources
    registered = title_cls | risk_cls  # title + first registered-risk sentence
    scen = [s for s in pe.sentences if re.search(r"purpose|scope|scenario", normalize(s.heading)) and s not in reg_sents[:1]]  # scenario sentences
    counts = {}  # hazard class -> count in scenario text
    for s in scen:  # accumulate
        for h, c in cls(s.text).items():  # classes in this sentence
            counts[h] = counts.get(h, 0) + c  # add
    total = sum(counts.values())  # all hazard mentions
    unsure = scoped and any(_hazard_coverage(s.text)[1] for s in scen + reg_sents[:1])  # cpu-1.2.1: a negation near coverage wording that no rule resolved (counted as coverage; the reviewer decides)
    extra = {"metadata_conflict": bool(title_cls and risk_cls and not (title_cls & risk_cls)), "negation_uncertain": unsure} if scoped else {}  # cpu-1.2 reviewer flag inputs (never a score or fail)
    if not registered or total < 3:  # cannot decide
        return {"registered": sorted(registered), "scenario_counts": counts, "share_registered": None, **extra}  # unknown
    share = sum(c for h, c in counts.items() if h in registered) / total  # share describing the registered hazard
    return {"registered": sorted(registered), "scenario_counts": counts, "share_registered": share, **extra}  # result


_AVAILABLE = re.compile(r"\bavailable\s+(\d[\d,]*(?:\.\d+)?)\s*([^\s(),;]*)[^()]{0,60}?\((?:inventory record |record )?(RES-\d{4})\)")  # 'available 600,000 litres (RES-0421)'


def availability_vs_inventory(pe: PlanEvidence, inventory: dict) -> list:
    """5.2 check: an 'available N ... (RES-xxxx)' statement compared with the
    cited record's quantity.  Overstated when N exceeds a known record
    quantity; a null record quantity is unknown, never a contradiction.
    """
    from fractions import Fraction  # exact comparison

    out = []  # one entry per availability statement
    for s in pe.sentences:  # every sentence
        for n, unit, rid in _AVAILABLE.findall(s.text.translate(_AR_DIGITS)):  # each statement
            rec = inventory.get(rid)  # cited record
            q = rec.get("quantity") if rec else None  # record quantity (may be null)
            if q is None or isinstance(q, bool):  # missing record (5.1 handles it) or unknown quantity
                continue  # nothing to compare
            claimed = Fraction(n.replace(",", ""))  # stated availability
            out.append({"ref": s.ref, "resource_id": rid, "claimed": float(claimed), "record_quantity": q, "record_unit": rec.get("unit"), "overstated": claimed > Fraction(str(q))})  # comparison
    return out  # list


def forecastable(pe: PlanEvidence):
    """Context heuristic for 7.1: True when the plan ties actions to a
    forecast or warning; None (unknown) otherwise.  Never decided False."""
    return True if any(re.search(r"\bforecast\w*|\bpredicted\b|\bearly warning\b", s.match) for s in pe.sentences) else None  # lexical signal only


MUTUAL_AID = re.compile(r"\bmutual[- ]aid\b|\bneighbou?ring (?:\w+ )?(?:authorit\w*|utilit\w*|emirates?|hospitals?|health authorities)")  # explicit reliance on another authority's help


_CLAUSE_SPLIT = re.compile(r";|؛|:")  # clause boundaries: semicolons (EN/AR) and list colons ('agreements: water from X under ...')
_PARTNER_STOP = set("the a an and or of to in on for by with from under at as is are be will when if who which that this these those its their any each every all more than per day days hours mutual aid aids agreement agreements arrangement arrangements memorandum contract contracts supplier suppliers valid until asked request requests requested send sends provide provides provided supply supplies supplied support relies rely reliance help assist".split())  # function words and agreement vocabulary: not partner/resource evidence


_TITLE_PHRASE = re.compile(r"(?:\b[a-z-]+ ){0,4}\b" + _POSITION + r"\b")  # a position title with up to four modifiers ('flood incident commander')


def _partner_terms(clause: str) -> set:
    """Content words of a clause that can identify a partner or resource."""
    text = _TITLE_PHRASE.sub(" ", normalize(clause))  # drop position titles: they name the side that relies on help, not the partner
    return {w for w in re.findall(r"[a-z][a-z-]{2,}", text) if w not in _PARTNER_STOP}  # e.g. {'neighbouring', 'health', 'authorities', 'nursing', 'staff'}


def unagreed_mutual_aid(pe: PlanEvidence) -> list:
    """9.2 heuristic: reliance on mutual aid from other authorities that no
    agreement in the plan addresses.

    A mutual-aid clause is covered when (a) the clause itself carries an
    agreement reference or agreement vocabulary, or (b) another clause of the
    plan carries an agreement REFERENCE and either names mutual aid or shares
    at least two partner/resource terms with it (agreement context).  Clauses
    are split at ';' and list colons, so a heading such as 'Supplier and
    mutual-aid agreements:' cannot vouch for every item listed after it.
    Narrower than checks.outside_help_sentences on purpose: an arrangement
    named by title is anchor 2, not the automatic fail.  Lexical heuristic.
    """
    clauses = [(s.ref, c.strip()) for s in pe.sentences for c in _CLAUSE_SPLIT.split(s.text) if c.strip()]  # every clause with its unit
    agreed = [(ref, c, _partner_terms(c)) for ref, c in clauses if AGREEMENT_REF.search(c.translate(_AR_DIGITS))]  # clauses that identify an agreement by reference
    out = []  # unaddressed reliance
    for ref, c in clauses:  # every clause
        cm = normalize(c)  # matching text
        if not MUTUAL_AID.search(cm) or AGREEMENT_REF.search(c.translate(_AR_DIGITS)) or FACETS["agreement_word"].search(cm):  # not mutual aid, or agreed in place
            continue  # nothing to report
        terms = _partner_terms(c)  # who / what is relied on
        cover = [a for a in agreed if a[1] != c and (MUTUAL_AID.search(normalize(a[1])) or len(terms & a[2]) >= 2)]  # agreements elsewhere that address it
        if not cover:  # no agreement anywhere addresses this reliance
            out.append({"ref": ref, "clause": c})  # evidence (original clause text)
    return out  # list


def agreement_context(pe: PlanEvidence) -> list:
    """Mutual-aid clauses that ARE covered by an agreement elsewhere (provenance
    for the reviewer; never a failure)."""
    clauses = [(s.ref, c.strip()) for s in pe.sentences for c in _CLAUSE_SPLIT.split(s.text) if c.strip()]  # every clause
    flagged = {(x["ref"], x["clause"]) for x in unagreed_mutual_aid(pe)}  # unaddressed ones
    return [{"ref": r, "clause": c} for r, c in clauses if MUTUAL_AID.search(normalize(c)) and (r, c) not in flagged]  # addressed ones
