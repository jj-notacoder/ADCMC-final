"""CPU assessment engine: data assembly, estimators, grouped validation and
rubric post-processing (deterministic NLP + conventional ML, no generative
model, no network).

Data
    `plan_rows(...)` turns one plan version into 44 criterion rows (features,
    region text, best supporting sentence, deterministic facts).  Labels come
    only from complete expert scorecards of DEVELOPMENT groups (gold
    development half through the guarded GoldStore, plus the WTR-001
    reference); planted defects are expectation checks, never training rows.
Estimators (fit on training-fold rows only)
    prior    per-criterion median (low) of training labels           (baseline B)
    rule     transparent facet scorer, no fitting                     (baseline A)
    linear   L2 logistic regression: 'multinomial', cumulative 'ordinal'
             thresholds (score >= 1..4, monotone, missing classes handled)
             or 'ridge' regression rounded to the scale              (baseline C+)
    trees    shallow extra-trees regressor on compact features
    Optional sparse blocks (fitted per fold): word TF-IDF, character TF-IDF,
    and criterion x token interactions ('3.2__trigger').
Post-processing (`finalize`, identical for every estimator)
    deterministic code scores override; code caps and CPU-heuristic caps lower
    a score; code-found fails stand whatever the score; score-based automatic
    fails follow the rubric, with the context restriction (7.1, 9.2) decided
    by CPU context heuristics; totals, verdict and conditions come from the
    existing exact-arithmetic scoring module.  Nothing learned overrides a
    verified deterministic fact.
"""

import hashlib  # cache keys
import json  # feature cache
from datetime import datetime  # pinned evaluation time
from fractions import Fraction  # exact scores
from pathlib import Path  # paths
from statistics import median_low  # conservative median

import numpy as np  # dense arrays
from scipy import sparse  # sparse blocks stay sparse

from . import evidence as E  # evidence extraction
from . import structured as ST  # typed governance / agreement / timing evidence (cpu-0.3)
from .adapter import plan_units  # units
from .checks import outside_help_sentences, run_checks  # deterministic checks
from .features import FEATURE_VERSION, AnchorSpace, criterion_row, generic_elements, load_spec  # features
from .pipeline import score_from_criteria  # exact totals and verdict

CPU_ENGINE_VERSION = "cpu-1.2.1"  # bump on any change that alters CPU outputs (cpu-1.1: one-family single-estimator release, 'heading_a2'; cpu-1.2: 'heading_a3' scenario negation/metadata repair; cpu-1.2.1 patch: clause-aware scenario exclusions after the hazard word)
GROUPS = ("fac", "anc", "pln", "chk", "rule", "prior")  # compact feature groups


def sha(obj) -> str:
    """Short stable hash of a JSON-serialisable object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]  # 64-bit prefix is enough for cache keys


def plan_facts(ds, cfg, plan: dict, other, links: list, mode: str = "heading") -> tuple:
    """(PlanEvidence, facts) for one plan record (+ its other-language record).

    facts = checks.run_checks output plus a 'cpu' block of lexical heuristics
    (scenario consistency, unagreed mutual aid, forecastable, outside help).
    """
    units = plan_units(plan)  # units
    facts = run_checks(plan, units, plan_units(other) if other else None, links, ds, datetime.fromisoformat(cfg["run"]["evaluation_time"]))  # code checks
    pe = E.extract(plan)  # evidence index
    t_eval = datetime.fromisoformat(cfg["run"]["evaluation_time"]).date()  # pinned evaluation date (agreement validity)
    ag = ST.agreement_coverage(pe, t_eval)  # structured 9.2 matching (provider, service, exclusions, status)
    phases = [u["ref"] for u in pe.units if "phase" in u["heading"].lower()]  # phase units (7.4)
    from .features import A3_MODES  # cpu-1.2 scenario repair modes

    facts["cpu"] = {"scenario": E.scenario_consistency(plan, pe, scoped=mode in A3_MODES), "unagreed_mutual_aid": [{"ref": r["ref"], "clause": r["clause"], "why": r["why"]} for r in ag["reliances"] if r["status"] == "unaddressed"], "agreement_unresolved": [r for r in ag["reliances"] if r["status"] == "unresolved"], "agreements": ag, "governance": ST.governance_evidence(pe), "timing": ST.timing_constraints(pe, phases), "forecastable": E.forecastable(pe), "outside_help": bool(outside_help_sentences(units)), "availability": E.availability_vs_inventory(pe, ds.inventory)}  # typed evidence + heuristics + availability arithmetic
    facts["review_flags"] += [f"agreement_unresolved_{r['ref']}" for r in facts["cpu"]["agreement_unresolved"]]  # reviewer decides, never a fail
    if facts["cpu"]["scenario"].get("metadata_conflict"):  # cpu-1.2: title and registered-risk sentence name different hazards
        facts["review_flags"].append("scenario_metadata_conflict: the title and the registered-risk sentence name different hazard classes; the reviewer confirms the registered scenario (no score or fail follows from this flag)")  # visible, never scored
    if facts["cpu"]["scenario"].get("negation_uncertain"):  # cpu-1.2.1: an unresolved negation near coverage wording in the scenario text
        facts["review_flags"].append("scenario_negation_uncertain: a scenario sentence negates something near coverage wording that no exclusion rule resolved; the hazard was counted as covered and the reviewer confirms (no score or fail follows from this flag)")  # visible, never scored
    return pe, facts  # evidence and facts


def _feature_code_sha() -> str:
    """Hash of every source file that produces feature rows, so a code edit
    can never be answered from a stale cache entry."""
    here = Path(__file__).resolve().parent  # package folder
    return sha([(n, hashlib.sha256((here / n).read_bytes()).hexdigest()) for n in ("evidence.py", "structured.py", "relations.py", "features.py", "checks.py", "text.py", "retrieval.py", "adapter.py", "cpu_model.py")])  # content hashes


def _json_default(o):
    """JSON fallback for sets/tuples (feature cache)."""
    return list(o) if isinstance(o, (set, frozenset, tuple)) else str(o)  # lists; anything else as text


def plan_rows(ds, cfg, base, plan_id: str, version: str, mode: str = "heading", anchors=None, cache_dir=None, record=None) -> dict:
    """44 criterion rows for one plan version, plus plan-level facts.

    record: optional (plan, other_language_plan, links) to assess an in-memory
    variant (robustness mutations); such variants are never cached.
    Otherwise cached on disk by (plan file hashes, links, versions, spec,
    terms, mode, evaluation time, rubric hash).
    """
    spec = load_spec(base / cfg["cpu"]["criterion_facets"])  # facet spec
    terms = json.loads((base / cfg["run"]["criterion_terms"]).read_text(encoding="utf-8"))  # search terms
    if record is None:  # a loaded plan version
        langs = ds.plans[(plan_id, version)]  # language versions
        lang = cfg["run"].get("primary_language", "en") if cfg["run"].get("primary_language", "en") in langs else sorted(langs)[0]  # assessed language
        other_lang = next((l for l in sorted(langs) if l != lang), None)  # other language
        plan, other, links = langs[lang]["plan"], (langs[other_lang]["plan"] if other_lang else None), ds.links_for(plan_id, version)  # records
        key = sha([plan_id, version, {l: langs[l]["sha256"] for l in langs}, links, E.EVIDENCE_VERSION, FEATURE_VERSION, _feature_code_sha(), spec, terms, mode, cfg["run"]["evaluation_time"], ds.rubric.sha256])  # content key
        path = Path(cache_dir) / f"{plan_id}_{version}_{key}.json" if cache_dir else None  # cache file
    else:  # in-memory variant
        plan, other, links = record  # supplied records
        lang, path = plan["language"], None  # never cached
    if path is not None and path.exists():  # cached features
        return json.loads(path.read_text(encoding="utf-8"))  # reuse
    pe, facts = plan_facts(ds, cfg, plan, other, links, mode)  # evidence and facts (scenario facts depend on the mode in cpu-1.2)
    anchors = anchors or AnchorSpace(ds.rubric)  # rubric-only TF-IDF space
    rows = []  # criterion rows
    for crit in ds.rubric.criteria:  # rubric order
        cid = crit["id"]  # ID
        r = criterion_row(pe, crit, spec[cid], terms.get(cid, {}), facts, anchors, mode, generic_elements(spec))  # features and evidence (generic elements: cpu-0.7 whole-plan topic search only)
        det = facts["deterministic_scores"].get(cid)  # code-decided score
        rows.append({"plan_id": plan_id, "version": version, "cid": cid, "domain": crit["domain"], **r, "det": det["score"] if det else None, "det_reason": det["reason"] if det else None})  # row
    out = {"plan_id": plan_id, "version": version, "language": lang, "rows": rows, "facts": {k: facts[k] for k in ("found_fails", "caps", "facility_flags", "facility_claims", "review_flags", "bilingual", "inventory_sentences", "relied_on_facilities", "outside_help", "cpu")}, "units": pe.units}  # plan record
    out = json.loads(json.dumps(out, ensure_ascii=False, default=_json_default))  # identical JSON-shaped object whether cached or not
    if path is not None:  # store
        path.parent.mkdir(parents=True, exist_ok=True)  # folder
        path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")  # cache entry
    return out  # rows + facts


def dev_labels(gold, reference_path) -> dict:
    """{plan_id: {"version", "scores", "verdict", "total", "auto_fails", "facility_flags"}}
    for complete expert scorecards of the development material only."""
    out = {}  # labels by plan
    for pid in gold.ids("development"):  # guarded: locked IDs refuse
        lab = gold.label(pid)  # label record
        out[pid] = {"version": lab["plan_version"], "scores": lab["scores"], "verdict": lab["verdict"], "total": lab["total"], "auto_fails": [a["criterion"] for a in lab["automatic_fails"]], "facility_flags": len(lab["facility_flags"]), "source": "gold_development"}  # one group
    ref = json.loads(Path(reference_path).read_text(encoding="utf-8"))  # worked-example reference
    exp = ref["expected_outputs"]  # its expected outputs
    out[ref["plan_id"]] = {"version": ref["plan_version"], "scores": {c["id"]: c["score"] for c in ref["criteria"]}, "verdict": exp.get("verdict_proposed", exp.get("verdict")), "total": exp["total"], "auto_fails": [a["criterion"] if isinstance(a, dict) else a for a in exp["automatic_fails"]], "facility_flags": len(exp["facility_flags"]), "source": "reference"}  # second label source
    return out  # 7 groups when the pack is unchanged


# ---------------------------------------------------------------- estimators

def _compact(rows: list, groups: tuple, prior: dict, own: list = None) -> np.ndarray:
    """Dense matrix of the selected compact feature groups (+ prior columns).

    The two prior columns are, in this order, the criterion's mean label (an
    ordinal-score mean, not class frequencies) and its lower median.
    own: optional per-row prior dicts (group cross-fitted encodings of
    TRAINING rows, cpu-0.6); None = every row uses `prior` (inference rows,
    and the legacy in-sample encoding of training rows).
    """
    names = sorted(k for k in rows[0]["features"] if k.split("_")[0] in groups or (k == "rule_level" and "rule" in groups))  # selected columns, stable order
    X = [[r["features"][k] for k in names] for r in rows]  # values
    if "prior" in groups:  # fold-fitted criterion prior columns
        pri = own if own is not None else [prior] * len(rows)  # which encoder each row uses
        X = [x + [p["mean"].get(r["cid"], p["global"]), p["median"].get(r["cid"], p["global"])] for x, r, p in zip(X, rows, pri)]  # criterion mean and median (global mean when the criterion is unseen)
    return np.asarray(X, dtype=float)  # (n, d)


class PriorModel:
    """Baseline B: per-criterion median_low of training labels."""

    name = "prior"  # identifier

    def fit(self, rows, y):
        """Store per-criterion conservative medians."""
        by = {}  # cid -> labels
        for r, v in zip(rows, y):  # group labels
            by.setdefault(r["cid"], []).append(v)  # append
        self.med = {c: median_low(v) for c, v in by.items()}  # lower median: never rounds up
        self.glob = median_low(list(y))  # fallback
        return self  # fitted

    def predict(self, rows):
        """Median of the row's criterion (global median when unseen)."""
        return np.asarray([self.med.get(r["cid"], self.glob) for r in rows])  # integer marks


class RuleModel:
    """Baseline A: transparent facet scorer (no fitting)."""

    name = "rule"  # identifier

    def fit(self, rows, y):
        """Nothing to learn."""
        return self  # unchanged

    def predict(self, rows):
        """The rule level computed with the features."""
        return np.asarray([r["rule_level"] for r in rows])  # 0..4


class LearnedModel:
    """Compact features (+ optional sparse text blocks) -> 0..4 mark.

    kind: 'multinomial' | 'ordinal' | 'ridge' | 'trees'.
    text: () or any of ('word', 'char', 'inter').
    """

    def __init__(self, kind="ordinal", groups=GROUPS, C=0.3, text=(), class_weight=None, max_text_features=3000, seed=0, alpha=3.0, depth=3, inter_domain=0.0, prior_mode="insample", decoder="median", cf_balance=False):
        """Store hyper-parameters (no fitting here).

        inter_domain > 0 adds domain x evidence interactions (Candidate A): the
        scaled evidence columns are repeated once per rubric domain (zero
        outside it) and multiplied by inter_domain, so the shared L2 penalty
        shrinks domain deviations much more than the shared slopes.
        """
        self.inter_domain = inter_domain  # 0 = shared slopes only (control)
        self.prior_mode = prior_mode  # 'insample' (cpu-0.1..0.5 behaviour) or 'crossfit' (cpu-0.6: training rows encoded from OTHER training groups only)
        self.decoder = decoder  # 'median' (count of P(>=k) >= 0.5, legacy) or 'ev' (round the expected mark sum_k P(>=k)); ordinal only
        self.cf_balance = cf_balance  # cpu-0.6: rescale C per head so synthetic rows do not weaken the effective regularisation
        self.kind, self.groups, self.C, self.text = kind, tuple(groups), C, tuple(text)  # main settings
        self.class_weight, self.max_text, self.seed, self.alpha, self.depth = class_weight, max_text_features, seed, alpha, depth  # secondary settings
        self.name = f"{kind}"  # identifier

    def _prior(self, rows, y) -> dict:
        """Criterion priors (mean label, lower median) from the human labels of
        the TRAINING rows passed in, computed at fit time.

        Legacy 'insample' policy (the frozen champion): training rows are
        encoded with a prior that includes their own label.  This is an
        overfitting risk inside training, NOT evidence that outer-validation
        or locked labels entered training (they never reach this function).
        The tested 'crossfit' option (cpu-0.6) is kept but not selected.
        No assessor notes, gold-only context flags or test labels are used."""
        by = {}  # cid -> labels
        for r, v in zip(rows, y):  # group
            by.setdefault(r["cid"], []).append(v)  # append
        return {"mean": {c: float(np.mean(v)) for c, v in by.items()}, "median": {c: float(median_low(v)) for c, v in by.items()}, "global": float(np.mean(y))}  # fold prior

    def _crossfit_priors(self, rows, y) -> list:
        """Group cross-fitted prior for each TRAINING row (cpu-0.6).

        A row of plan group G is encoded with criterion statistics of the
        other training groups only, so its own label (and its group's) never
        enters its own input.  Groups are plan lineages (`plan_id`).  Needs at
        least two training groups.  Example: groups A (label 1) and B (label
        3) for criterion 9.3 -> A's row gets mean 3, B's row gets mean 1.
        """
        gids = [r["plan_id"] for r in rows]  # lineage of every training row
        if len(set(gids)) < 2:  # nothing to cross-fit against
            raise ValueError("cross-fitted priors need at least two training groups")  # loud, no in-sample fallback
        enc = {g: self._prior([r for r, h in zip(rows, gids) if h != g], np.asarray([v for v, h in zip(y, gids) if h != g])) for g in sorted(set(gids))}  # one encoder per held-in group, fitted without that group
        return [enc[g] for g in gids]  # per-row encoder

    def _matrix(self, rows, fit: bool, own: list = None):
        """Feature matrix; scaler and text vectorizers are fitted only when fit=True.
        own: per-row prior encodings for training rows (see _compact)."""
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # lazy import
        from sklearn.preprocessing import StandardScaler  # lazy import

        cols = sorted(k for k in rows[0]["features"] if k.split("_")[0] in self.groups or (k == "rule_level" and "rule" in self.groups))  # column names in _compact order
        if fit:  # remember the training columns (cpu-0.6 guard)
            self.cols_ = cols  # fitted attribute
        elif getattr(self, "cols_", None) is not None and cols != self.cols_:  # rows built with other features: values would land in the wrong columns
            raise ValueError(f"feature columns differ from training ({len(cols)} vs {len(self.cols_)}); rebuild features with the training FEATURE_VERSION")  # loud, never silent misalignment
        if any(sorted(k for k in r["features"] if k.split("_")[0] in self.groups or (k == "rule_level" and "rule" in self.groups)) != cols for r in rows[1:]):  # every row must carry the same columns as the first
            raise ValueError("rows carry different feature columns")  # loud
        Xc = _compact(rows, self.groups, self.prior_, own)  # dense compact block
        if fit:  # training fold only
            self.scaler_ = StandardScaler().fit(Xc)  # scaling fitted on training rows
        Z = self.scaler_.transform(Xc)  # scaled compact block
        blocks = [sparse.csr_matrix(Z)]  # shared slopes
        if getattr(self, "inter_domain", 0.0):  # domain deviations of the evidence slopes (Candidate A); models saved before cpu-0.4 lack the attribute and mean 0
            names = sorted(k for k in rows[0]["features"] if k.split("_")[0] in self.groups or (k == "rule_level" and "rule" in self.groups))  # same column order as _compact
            ev = [i for i, k in enumerate(names) if k.split("_")[0] in ("fac", "anc", "rel", "lvl") or k == "rule_level"]  # evidence columns only (no plan-level rates or priors)
            doms = sorted({str(r["domain"]) for r in rows}) if fit else self.doms_  # domains seen in training
            if fit:  # remember the domain order
                self.doms_ = doms  # fitted attribute
            D = np.zeros((len(rows), len(self.doms_) * len(ev)))  # interaction block
            for i, r in enumerate(rows):  # one row per criterion mark
                if str(r["domain"]) in self.doms_:  # known domain
                    j = self.doms_.index(str(r["domain"]))  # its slot
                    D[i, j * len(ev):(j + 1) * len(ev)] = Z[i, ev]  # copy the evidence values into the domain's slot
            blocks.append(sparse.csr_matrix(D * getattr(self, "inter_domain", 0.0)))  # down-weighted (stronger effective shrinkage)
        for t in self.text:  # optional sparse blocks
            docs = [r["text"] for r in rows] if t != "inter" else [" ".join(f"{r['cid']}__{w}" for w in set(r["text"].split())) for r in rows]  # region text or criterion-prefixed tokens
            if fit:  # vectorizer vocabulary and IDF from training rows only
                if t == "word":  # word uni/bigrams
                    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=self.max_text, sublinear_tf=True)  # bounded vocabulary
                elif t == "char":  # character n-grams within word boundaries
                    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=self.max_text, sublinear_tf=True)  # bounded vocabulary
                else:  # criterion x token interactions (binary)
                    v = CountVectorizer(min_df=2, max_features=self.max_text, binary=True, token_pattern=r"\S+")  # prefixed tokens
                setattr(self, f"vec_{t}_", v.fit(docs))  # fitted on training docs
            blocks.append(getattr(self, f"vec_{t}_").transform(docs) * (1.0 if t != "inter" else 0.3))  # sparse block (interactions down-weighted)
        return sparse.hstack(blocks).tocsr()  # stays sparse

    def fit(self, rows, y, aux=None):
        """Fit priors, scaler, vectorizers and the estimator on training rows.

        aux: optional synthetic interval rows (E50 challenger C1), each
        {"row", "lo", "hi", "weight"}.  Priors, scaling and vectorizers are
        fitted on the human rows only.  For threshold k the row's target is
        known only when k <= lo (score >= k holds) or k > hi (it does not);
        otherwise the row is left out of that threshold.  Ordinal only.
        """
        from sklearn.ensemble import ExtraTreesRegressor  # lazy imports
        from sklearn.linear_model import LogisticRegression, Ridge  # linear estimators (L2-regularised)

        y = np.asarray(y)  # labels
        aux = list(aux or [])  # synthetic rows; empty for every other configuration
        if aux and self.kind != "ordinal":  # interval targets are defined for cumulative thresholds only
            raise ValueError("interval training rows need the ordinal estimator")  # loud, no silent fallback
        self.prior_ = self._prior(rows, y)  # inference encoder: all training groups (human labels only)
        own = self._crossfit_priors(rows, y) if getattr(self, "prior_mode", "insample") == "crossfit" and "prior" in self.groups else None  # training-row encodings without their own group (None = legacy in-sample)
        X = self._matrix(rows, fit=True, own=own)  # features (scaler fitted on human rows)
        Xa = self._matrix([a["row"] for a in aux], fit=False) if aux else None  # synthetic rows in the same feature space
        if self.kind == "multinomial":  # one softmax model over observed classes
            self.est_ = LogisticRegression(C=self.C, max_iter=5000, class_weight=self.class_weight).fit(X, y)  # L2, lbfgs (deterministic)
        elif self.kind == "ordinal":  # cumulative thresholds score >= k
            self.est_ = {}  # k -> model or constant probability
            for k in (1, 2, 3, 4):  # thresholds
                t = (y >= k).astype(int)  # binary target
                keep = [i for i, a in enumerate(aux) if k <= a["lo"] or k > a["hi"]]  # synthetic rows whose threshold-k target is determined
                if t.min() == t.max():  # a fold without one class gets a constant (human labels decide, as before)
                    self.est_[k] = float(t[0])  # constant probability
                elif not keep:  # no synthetic information: exactly the control fit
                    self.est_[k] = LogisticRegression(C=self.C, max_iter=5000, class_weight=self.class_weight).fit(X, t)  # unchanged path
                else:  # human rows (weight 1) + determined synthetic rows (their weight)
                    Xk = sparse.vstack([X, Xa[keep]]).tocsr()  # stacked design
                    tk = np.concatenate([t, [int(k <= aux[i]["lo"]) for i in keep]])  # 1 when the lower bound already reaches k, else 0 (k above the upper bound)
                    wk = np.concatenate([np.ones(len(t)), [aux[i]["weight"] for i in keep]])  # down-weighted training aids
                    Ck = self.C * len(t) / wk.sum() if getattr(self, "cf_balance", False) else self.C  # cpu-0.6: same data-to-penalty balance as the human-only fit (sklearn sums weighted losses)
                    self.est_[k] = LogisticRegression(C=Ck, max_iter=5000, class_weight=self.class_weight).fit(Xk, tk, sample_weight=wk)  # weighted fit
        elif self.kind == "ridge":  # regression on the ordinal scale
            self.est_ = Ridge(alpha=self.alpha).fit(X, y)  # L2
        elif self.kind == "trees":  # shallow tree ensemble on compact features only
            self.est_ = ExtraTreesRegressor(n_estimators=300, max_depth=self.depth, min_samples_leaf=5, random_state=self.seed, n_jobs=2).fit(X.toarray(), y)  # dense compact block is small
        else:  # configuration error
            raise ValueError(f"unknown kind {self.kind}")  # loud
        return self  # fitted

    def cum_proba(self, rows) -> np.ndarray:
        """Ordinal only: monotone P(score >= k), k = 1..4, shape (n, 4)."""
        X = self._matrix(rows, fit=False)  # features
        P = np.column_stack([np.full(X.shape[0], m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for k, m in sorted(self.est_.items())])  # raw threshold probabilities
        return np.minimum.accumulate(P, axis=1)  # enforce P(>=1) >= P(>=2) >= ... (consistent cumulative probabilities)

    def predict(self, rows):
        """Integer marks 0..4."""
        if self.kind == "ordinal" and getattr(self, "decoder", "median") == "ev":  # cpu-0.6 expected-value decoder (no fitted parameters)
            return np.clip(np.floor(self.cum_proba(rows).sum(axis=1) + 0.5), 0, 4).astype(int)  # E[mark] = sum_k P(>=k), rounded half up
        if self.kind == "ordinal":  # median of the cumulative distribution
            return (self.cum_proba(rows) >= 0.5).sum(axis=1)  # number of thresholds passed
        X = self._matrix(rows, fit=False)  # features
        if self.kind == "multinomial":  # most probable observed class
            return self.est_.predict(X)  # labels
        raw = self.est_.predict(X.toarray() if self.kind == "trees" else X)  # continuous prediction
        return np.clip(np.floor(raw + 0.5), 0, 4).astype(int)  # round half up, clip to the scale


FAMILY = {"ordinal": "cpu:linear-ordinal-logistic (scikit-learn)", "multinomial": "cpu:linear-multinomial-logistic (scikit-learn)", "ridge": "cpu:linear-ridge (scikit-learn)", "trees": "cpu:tree-ensemble-extra-trees (scikit-learn)", "rule": "cpu:deterministic-facet-rules", "prior": "cpu:criterion-prior"}  # truthful method lineage of each estimator kind (not an LLM family)


class PanelModel:
    """Independently fitted estimators of different method lineages; each is
    fitted on the same training fold and never sees another's output.
    predict() returns, per row, {"median": exact Fraction, "members": [int],
    "names": [str]}; the median is the brief's panel aggregation."""

    name = "panel"  # identifier

    def __init__(self, members: list):
        """members: configuration dicts of single estimators (each needs 'name')."""
        kinds = [m["model"] for m in members]  # lineages
        if len(set(kinds)) != len(kinds) or len(kinds) < 2:  # duplicates or seeds of one model are not a panel
            raise ValueError("a panel needs >= 2 estimators of different kinds")  # refuse
        self.members = members  # configurations

    def fit(self, rows, y):
        """Fit every member independently on the same training rows."""
        self.models_ = [make_model(m).fit(rows, y) for m in self.members]  # blind, independent fits (each member's own configuration sets its prior mode)
        return self  # fitted

    def predict(self, rows):
        """Per-row member marks and their exact median."""
        from .aggregate import exact_median  # same median as the LLM panel

        marks = [[int(v) for v in m.predict(rows)] for m in self.models_]  # one list per member
        return [{"median": exact_median([mk[i] for mk in marks]), "members": [mk[i] for mk in marks], "names": [m["name"] for m in self.members]} for i in range(len(rows))]  # per row


def make_model(conf: dict):
    """Estimator from a configuration dict (see cpu_experiments.CONFIGS)."""
    if conf["model"] == "panel":  # independent estimators + median
        return PanelModel(conf["members"])  # panel
    if conf["model"] == "prior":  # baseline B
        return PriorModel()  # no settings
    if conf["model"] == "rule":  # baseline A
        return RuleModel()  # no settings
    return LearnedModel(kind=conf["model"], groups=tuple(conf.get("groups", GROUPS)), C=conf.get("C", 0.3), text=tuple(conf.get("text", ())), class_weight=conf.get("class_weight"), alpha=conf.get("alpha", 3.0), depth=conf.get("depth", 3), inter_domain=conf.get("inter_domain", 0.0), prior_mode=conf.get("prior_mode", "insample"), decoder=conf.get("decoder", "median"), cf_balance=bool(conf.get("cf", {}).get("balance", False)))  # learned estimator (defaults reproduce cpu-0.5)


# ------------------------------------------------------- rubric post-processing

def finalize(prec: dict, preds: dict, rubric, cfg, policy: str = "apply", heuristic_caps=()) -> dict:
    """Apply deterministic facts and rubric rules to one plan's predictions.

    prec:   plan_rows output; preds: {cid: int raw estimator mark}
    policy: 'apply' - a predicted mark at or below the automatic-fail maximum
                      proposes the fail (context-restricted fails need the
                      CPU context heuristic to say True);
            'flag'  - such predicted fails are only review flags; only code
                      facts and CPU heuristics can fail a plan.
    heuristic_caps: subset of ('key', 'coverage'), CPU heuristics, flagged:
            'key'      - anchor-defining element (spec 'key') absent from the
                         region -> capped at the anchor 0/1 level it implies;
            'coverage' - fewer than half of the anchor-3 elements present
                         in the region, or a spec 'must3' element not asserted
                         -> capped at 2 (anchor 3 needs all);
            'count'    - spec 'count_caps': with k of the listed elements
                         present, the mark is capped at caps[k] (e.g. 10.3:
                         neither distribution list nor version table -> 0,
                         only one -> 1);
            'sequence' - 7.4: an explicit timing contradiction (an action that
                         starts after its own deadline, or is timed before the
                         event it follows) -> capped at 2 (cpu-0.3; reordered
                         sentences with unchanged times are not penalised).
            'anchor2'  - cpu-1.1 ('heading_a2' rows): the anchor-2 qualifier of
                         spec 'a2' is unmet (the topic is only named, e.g.
                         'Any shortfall will be addressed' for 5.4) -> capped
                         at 1; never applied to a criterion that carries an
                         automatic-fail rule (flagged instead).
    The cpu-0.2 'af_floor' (raise an estimate to the lowest non-failing
    mark) was removed in cpu-0.3: that mark is not a rubric anchor and the
    rule never changed a development result (EXPERIMENTS.md E30).
    Returns criterion records, automatic fails, totals, verdict, conditions,
    and `verdict_sensitivity` (review aid).
    """
    facts = prec["facts"]  # code facts
    crit_by = {c["id"]: c for c in rubric.criteria}  # rubric criteria
    band = cfg.get("cpu", {}).get("auto_fail_band", "rubric_max")  # cpu-0.9 policy: 'rubric_max' (score <= auto_fail_max_score, rubric file + pack README) or 'zero_only' (the brief's "scores 0"); unresolved externally
    if band not in ("rubric_max", "zero_only"):  # unknown setting: refuse rather than guess
        raise ValueError(f"unknown auto_fail_band {band!r}")  # loud
    def fail_max(c: dict):  # effective score-triggered fail maximum under the policy (None = no score-triggered fail)
        mx = c.get("auto_fail_max_score")  # rubric value
        return None if mx is None else (0 if band == "zero_only" else mx)  # policy applied; text-found fails are unaffected
    found = {}  # cid -> code-found fail reasons
    for f in facts["found_fails"]:  # code-found fails
        found.setdefault(f["criterion"], []).append({"reason": f["reason"], "decided_by": "code"})  # verified fact
    if facts["cpu"]["unagreed_mutual_aid"]:  # 9.2 heuristic (found whatever the score)
        found.setdefault("9.2", []).append({"reason": "Mutual aid relied on with no agreement named: " + "; ".join(f"[{x['ref']}] {x['clause']}" for x in facts["cpu"]["unagreed_mutual_aid"]), "decided_by": "cpu_heuristic"})  # lexical heuristic
    caps = {c: (v[0], v[1], "code") for c, v in facts["caps"].items()}  # code caps
    scen = facts["cpu"]["scenario"]  # 2.1 heuristic
    if scen["share_registered"] == 0:  # scenario text never describes the registered hazard
        caps["2.1"] = (1, f"scenario sections describe {sorted(scen['scenario_counts'])}, never the registered hazard {scen['registered']}", "cpu_heuristic")  # anchor 1 at most
    over = [x for x in facts["cpu"]["availability"] if x["overstated"]]  # 'available N (RES-x)' above the record quantity
    if any(x["possible_overstatement"] for x in facts["inventory_sentences"]) or over:  # claimed quantity above the cited records (5.2 anchor 2)
        caps["5.2"] = (2, "a claimed quantity exceeds the cited inventory records (availability overstated)" + (": " + ", ".join(f"{x['resource_id']} available {x['claimed']:g} vs record {x['record_quantity']}" for x in over) if over else ""), "code_arithmetic")  # 5.1 existence is a separate check
    context = {"hazard_forecastable": facts["cpu"]["forecastable"], "relies_on_outside_help": True if facts["cpu"]["outside_help"] else None}  # CPU context (None = unknown)
    recs, auto_fails, flags = {}, [], []  # outputs
    for r in prec["rows"]:  # criterion rows in rubric order
        cid, crit = r["cid"], crit_by[r["cid"]]  # ids
        rf = []  # criterion flags
        if r["det"] is not None:  # code decided the score
            score, status = r["det"], "deterministic"  # verified
            rf.append("deterministic")  # visible
        else:  # estimator mark
            pv = preds[cid]  # single mark or panel prediction
            panel = pv if isinstance(pv, dict) else None  # panel members, if any
            score, status = (pv["median"], "cpu_panel_median") if panel else (Fraction(int(pv)), "cpu_estimate")  # exact mark
            if panel and max(panel["members"]) - min(panel["members"]) >= 2:  # judges differ by 2 or more (brief)
                rf.append("judge_disagreement")  # visible
        if "key" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"]["fac_key_missing"] and cid not in caps:  # anchor-defining element absent (heuristic)
            caps[cid] = (int(r["features"]["fac_key_level"]), "anchor-defining element absent from the mapped sections", "cpu_heuristic")  # ceiling from the rubric anchor
        elif "coverage" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"]["fac_core_region"] < 0.5 and not r["features"]["fac_absent"] and cid not in caps:  # most anchor-3 elements missing
            caps[cid] = (2, "fewer than half of the anchor-3 elements found in the mapped sections", "cpu_heuristic")  # anchor 3 requires every element
        elif "coverage" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"]["fac_must3_missing"] and cid not in caps:  # must-have element not asserted
            caps[cid] = (2, "an element anchor 3 requires is not stated (or only negated/hedged) in the mapped sections", "cpu_heuristic")  # anchor 3 unreachable
        if "eligibility" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"].get("fac_mention_only") and (cid not in caps or caps[cid][0] > 1):  # cpu-0.7: no eligible topic evidence anywhere in the plan
            if fail_max(crit) is not None and fail_max(crit) >= 1 and (mark(pv) > fail_max(crit)):  # cpu-0.7.1 safeguard: the ceiling would itself create an automatic fail the estimate (the only judge) did not propose
                rf.append("mention_only_suspected_not_applied:a lexical heuristic may not create an automatic fail; reviewer to check for evidence beyond a heading")  # heuristic suspicion stays a flag, never a semantic fail assertion
            else:  # no fail can follow from the ceiling
                caps[cid] = (1, "no eligible sentence under the matching heading (empty, or only vocabulary/hypothetical/missing-annex pointers) and no topic evidence elsewhere (anchor 1: mention only)", "cpu_heuristic")  # rubric anchor 1 ceiling (lexical heuristic)
        if "anchor2" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"].get("fac_a2_missing") and (cid not in caps or caps[cid][0] > 1):  # cpu-1.1: the topic is only named (anchor-2 qualifier unmet)
            if fail_max(crit) is not None:  # a ceiling on a fail-bearing criterion could create an automatic fail from a lexical heuristic
                rf.append("anchor2_unmet_not_applied:criterion carries an automatic-fail rule; a lexical ceiling may not create a fail")  # stays a flag (spec 'a2' is only set on criteria without a fail rule)
            else:  # no fail can follow
                caps[cid] = (1, "anchor 1 only: " + ((r.get("anchor2") or {}).get("why") or "anchor-2 qualifier unmet"), "cpu_heuristic")  # rubric anchor-1 ceiling with the anchor text that decided it
        if "count" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"].get("fac_count_cap", 4) < 4 and (cid not in caps or caps[cid][0] > r["features"]["fac_count_cap"]):  # e.g. 10.3 with one of distribution list / version table
            caps[cid] = (int(r["features"]["fac_count_cap"]), "only some of the separately required elements exist (anchor 0/1 count rule)", "cpu_heuristic")  # anchor-defined ceiling
        if "sequence" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r["features"].get("fac_sequence_violations", 0) > 0 and (cid not in caps or caps[cid][0] > 2):  # timings run backwards within a phase
            caps[cid] = (2, "explicit timing contradiction in a phase (an action starts after its own deadline or precedes the event it follows)", "cpu_heuristic")  # anchor 3 needs a sequence
        capped_by = None  # kind of check that lowered the mark, if any
        if cid in caps and score > caps[cid][0]:  # anchor-implied ceiling
            score = caps[cid][0]  # lower
            capped_by = caps[cid][2]  # 'code', 'code_arithmetic' or 'cpu_heuristic'
            rf.append(f"capped_by_{caps[cid][2]}:{caps[cid][1]}")  # say why and by what kind of check
        af = None  # automatic fail record
        max_af, when = fail_max(crit), crit.get("auto_fail_applies_when")  # rubric rule under the fail-band policy
        supported_by = capped_by or (caps[cid][2] if cid in caps and caps[cid][0] <= score else None)  # a check whose ceiling alone puts the mark this low (it need not have lowered it)
        if "bounds" in heuristic_caps and status in ("cpu_estimate", "cpu_panel_median") and r.get("bounds"):  # symmetric anchor consistency (relations.anchor_bounds)
            b = r["bounds"]  # floor / ceiling from explicit anchor elements
            code_cap = caps[cid][0] if cid in caps and caps[cid][2] in ("code", "code_arithmetic") else 4  # a code fact always wins
            if score > b["ceiling"]:  # the anchor-defining element is absent
                score = Fraction(b["ceiling"])  # lower to the anchor it defines
                capped_by = capped_by or "cpu_heuristic"  # provenance
                rf.append(f"anchor_ceiling_{b['ceiling']}:{b['why']}")  # say why
            elif score < b["floor"] <= code_cap:  # the cited evidence defines a higher anchor
                rf.append(f"anchor_floor_{b['floor']}:{b['why']} [§{b['span']['ref']}]")  # say why and where
                score = Fraction(b["floor"])  # the anchor level the evidence defines (not 'lowest non-failing')
        supported_by = capped_by or (caps[cid][2] if cid in caps and caps[cid][0] <= score else None)  # recomputed after anchor bounds
        decided = "code" if status == "deterministic" or supported_by in ("code", "code_arithmetic") else ("cpu_heuristic" if supported_by == "cpu_heuristic" else status)  # who actually supports the low mark
        if cid in found:  # found fails stand whatever the score
            x = found[cid][0]  # first reason
            af = {"criterion": cid, "reason": x["reason"], "source": "found", "decided_by": x["decided_by"]}  # fail
        elif max_af is not None and score <= max_af:  # score-based fail candidate
            ctx = context.get(when) if when else True  # context restriction
            unanimous = not (decided == "cpu_panel_median" and any(m > max_af for m in preds[cid]["members"]))  # brief: a panel-proposed fail needs every judge at or below the maximum
            if ctx is True and unanimous and (policy == "apply" or decided not in ("cpu_estimate", "cpu_panel_median")):  # fail counts
                af = {"criterion": cid, "reason": crit.get("auto_fail_en"), "source": "score", "decided_by": decided}  # fail
            else:  # context unknown, policy 'flag', or a non-unanimous panel
                rf.append("auto_fail_not_unanimous" if not unanimous else ("auto_fail_candidate_unconfirmed" if ctx is True else "auto_fail_context_unknown"))  # reviewer decides (mark stays as estimated)
        if af and af["decided_by"] != "code":  # anything not verified by code needs a person
            rf.append("auto_fail_not_verified_by_code")  # reviewer attention
        held = [x for x in rf if x.startswith(("auto_fail_not_unanimous", "auto_fail_candidate_unconfirmed", "auto_fail_context_unknown", "mention_only_suspected"))]  # fail candidates not asserted
        event = None  # cpu-0.9 failure-event provenance (active fail or held candidate)
        if af or held:  # something to record
            members = list(preds[cid]["members"]) if status == "cpu_panel_median" else []  # panel marks, if any
            raw = mark(preds[cid]) if status in ("cpu_estimate", "cpu_panel_median") else None  # the judge-side mark before adjustments
            event = {"status": "active" if af else "held", "source": af["source"] if af else "score", "authority": af["decided_by"] if af else decided, "rule": {"auto_fail_max_score": crit.get("auto_fail_max_score"), "band_policy": band, "effective_max": max_af, "applies_when": when, "text": crit.get("auto_fail_en")}, "raw_mark": raw, "final_mark": float(score), "adjusted_by": capped_by, "judges_required": len(members) if members else (1 if status == "cpu_estimate" else 0), "judges_in_band": (sum(1 for x in members if max_af is not None and x <= max_af) if members else (int(raw is not None and max_af is not None and raw <= max_af))), "agreement": None if status == "deterministic" else (not members or all(max_af is not None and x <= max_af for x in members)), "held_because": held, "reason": af["reason"] if af else crit.get("auto_fail_en")}  # complete record
        score = Fraction(score)  # exact
        recs[cid] = {"id": cid, "score": int(score) if score.denominator == 1 else None, "score_exact": float(score), "judge_scores": list(preds[cid]["members"]) if status == "cpu_panel_median" else [], "failure_event": event, "status": status, "flags": rf + (["fractional_median"] if score.denominator != 1 else []), "automatic_fail": af}  # record (x.5 median -> score null + score_exact, DECISIONS C1)
        if af:  # collect
            auto_fails.append(af)  # list
    scores = {c: Fraction(str(v["score_exact"])) for c, v in recs.items()}  # exact marks (x.5 allowed for even panels)
    fcc = tuple(cfg["run"].get("facility_condition_criteria", ["8.4"]))  # condition order setting
    res = score_from_criteria(rubric, scores, auto_fails, facts["facility_flags"], cfg["run"].get("near_threshold_margin", 3), fcc)  # existing exact arithmetic + verdict rules
    sens = verdict_sensitivity(rubric, recs, scores, auto_fails, facts["facility_flags"], res["verdict"])  # reviewer aid only; verdict rules unchanged
    return {"criteria": recs, "automatic_fails": auto_fails, "result": res, "context": context, "caps": {c: list(v) for c, v in caps.items()}, "verdict_sensitivity": sens}  # plan result


def verdict_sensitivity(rubric, recs: dict, scores: dict, auto_fails: list, facility_flags: list, verdict: str) -> list:
    """Estimated criteria whose mark, moved by one point, would change the
    proposed verdict through totals or domain thresholds (automatic fails held
    fixed).  A review aid for near-threshold plans; it never changes a score,
    a threshold or the proposed verdict.  Returns ['10.3+1', '9.1-1', ...].
    """
    from . import scoring as S  # exact domain/total/verdict functions

    out = []  # sensitive moves
    for cid, rec in recs.items():  # every criterion
        if rec["status"] not in ("cpu_estimate", "cpu_panel_median"):  # code-decided marks are not uncertain in this sense
            continue  # skip
        for d in (-1, 1):  # one point down / up
            v = Fraction(str(rec["score_exact"])) + d  # moved mark
            if not 0 <= v <= 4:  # outside the scale
                continue  # skip
            moved = {**scores, cid: Fraction(v)}  # one change
            ds = S.domain_scores(rubric, moved)  # exact domains
            alt = S.propose_verdict(S.total_score(rubric, ds), min(ds.values()), bool(auto_fails), S.weight_scored_4_pct(rubric, moved), bool(facility_flags), rubric.verdict_rules)  # verdict under the same rules
            if alt != verdict:  # one point flips it
                out.append(f"{cid}{'+' if d > 0 else '-'}1->{alt}")  # record
    return out  # list


def as_pred(v):
    """Single-estimator marks become ints; panel predictions stay dicts."""
    return v if isinstance(v, dict) else int(v)  # normalised prediction


def mark(v) -> float:
    """Numeric value of a prediction (panel: its exact median)."""
    return float(v["median"]) if isinstance(v, dict) else float(v)  # raw estimator value


def group_kfold_predict(rows_by_plan: dict, labels: dict, conf: dict) -> dict:
    """Leave-one-group-out predictions for every labelled development plan.

    rows_by_plan: {plan_id: plan_rows output}; labels: dev_labels output.
    Each fold fits priors, scaling, vectorizers and the estimator on the other
    groups' non-deterministic rows only.  Returns {plan_id: {cid: mark}}.
    """
    out = {}  # held-out predictions
    for held in sorted(labels):  # one fold per group (plan lineage)
        train = [(r, labels[p]["scores"][r["cid"]]) for p in sorted(labels) if p != held for r in rows_by_plan[p]["rows"] if r["det"] is None]  # other groups, model rows only
        if conf.get("permute_seed") is not None:  # diagnostic null (D3): break the evidence-label link, keep criterion marginals and group structure
            train = _permute_within_criterion(train, conf["permute_seed"])  # training labels only; held-out labels are never read here
        model = _fit(conf, train, _aux(rows_by_plan, [p for p in sorted(labels) if p != held], conf))  # fit on training fold only (with its own groups' descendants, if any)
        test = rows_by_plan[held]["rows"]  # held-out plan
        out[held] = dict(zip([r["cid"] for r in test], [as_pred(v) for v in model.predict(test)]))  # marks (panel: median + member marks)
    return out  # OOF marks


def fit_full(rows_by_plan: dict, labels: dict, conf: dict):
    """Fit one estimator on every labelled development group (final artifact)."""
    train = [(r, labels[p]["scores"][r["cid"]]) for p in sorted(labels) for r in rows_by_plan[p]["rows"] if r["det"] is None]  # all model rows
    return _fit(conf, train, _aux(rows_by_plan, sorted(labels), conf))  # fitted estimator


def _permute_within_criterion(train: list, seed: int) -> list:
    """Diagnostic null: within each criterion, training labels are shuffled
    among the training groups (one label per group and criterion), so the
    label distribution of every criterion is kept while evidence no longer
    matches its own label."""
    rng = np.random.default_rng(seed)  # fixed seed
    by = {}  # criterion -> indices
    for i, (r, _) in enumerate(train):  # group positions
        by.setdefault(r["cid"], []).append(i)  # index
    y = [v for _, v in train]  # labels
    for idx in by.values():  # each criterion
        perm = rng.permutation(len(idx))  # shuffled order
        vals = [train[idx[j]][1] for j in perm]  # permuted labels
        for i, v in zip(idx, vals):  # reassign
            y[i] = v  # permuted label
    return [(r, v) for (r, _), v in zip(train, y)]  # same rows, permuted labels


def _cap_synthetic(aux: list, rows_by_plan: dict, cap: float) -> list:
    """Scale synthetic weights so each parent's total is at most `cap` x its
    human estimator-row count (cpu-0.6): many variants never outweigh one real plan."""
    out = []  # capped rows
    for p in sorted({a["parent"] for a in aux}):  # each parent group
        mine = [a for a in aux if a["parent"] == p]  # its descendants
        human = sum(1 for r in rows_by_plan[p]["rows"] if r["det"] is None)  # its human-labelled estimator rows
        tot = sum(a["weight"] for a in mine)  # synthetic weight
        f = min(1.0, cap * human / tot) if tot else 1.0  # shrink factor
        out += [{**a, "weight": a["weight"] * f} for a in mine]  # capped copies
    return out  # same rows, capped weights


def _aux(rows_by_plan: dict, groups: list, conf: dict):
    """Synthetic interval rows descended from the given TRAINING groups only (None when the configuration has none)."""
    if not conf.get("cf"):  # every configuration except the E50 challenger C1
        return None  # no training aids
    missing = [p for p in groups if "synthetic" not in rows_by_plan[p]]  # rows prepared without descendants
    if missing:  # never fall back silently to plain training
        raise ValueError(f"counterfactual configuration but no synthetic rows attached for {missing}")  # loud
    out = [s for p in groups for s in rows_by_plan[p]["synthetic"]]  # descendants travel with their parent group
    if any(s["parent"] not in groups for s in out):  # structural guard: a held-out group's descendant must never train
        raise ValueError("synthetic row from a group outside the training fold")  # loud
    if conf["cf"].get("cap") is not None:  # cpu-0.6 per-parent weight cap
        out = _cap_synthetic(out, rows_by_plan, conf["cf"]["cap"])  # capped weights
    return out  # training aids


def _fit(conf: dict, train: list, aux):
    """Fit the configured estimator; synthetic rows are passed only when present."""
    rows, y = [t[0] for t in train], [t[1] for t in train]  # human rows and labels
    return make_model(conf).fit(rows, y) if aux is None else make_model(conf).fit(rows, y, aux=aux)  # control path unchanged
