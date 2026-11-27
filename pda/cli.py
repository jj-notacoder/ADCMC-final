"""Command-line interface:  python -m pda <command> [options]

Commands
    validate-data              schema-validate every input record; print the audit
    check PLAN [--version V]   deterministic checks only (no model calls)
    worked-example             reference-score arithmetic for PLN-WTR-001
    score PLAN [--version V]   full pipeline; writes runs/<...>.scorecard.json
    dev-eval                   score development material, compare with labels,
                               append an experiment record
    freeze --selected TAG      write experiments/frozen.json (code hash + judges)
    final-eval --frozen-manifest FILE
                               score the LOCKED half once with a frozen config
    cpu-cv | cpu-train | cpu-score PLAN | cpu-robustness | cpu-freeze |
    cpu-final-eval             CPU engine (see pda/cpu_cli.py); no credentials,
                               no model calls, no network
Common options
    --config FILE   (default config/default.toml)
    --judges a,b,c  use only these configured judges (by name)
    --replay-only   never call a model; fail on a cache miss
"""

import argparse  # command-line parsing
import hashlib  # code hashes for experiment records
import json  # outputs
import sys  # exit codes
from datetime import datetime, timezone  # experiment timestamps (not used in scoring)
from pathlib import Path  # paths

from .adapter import load_dataset  # data boundary
from .evaluation import GoldStore, always_refused_baseline, evaluate  # metrics
from .models import CachedClient, make_client  # model interface
from .pipeline import PIPELINE_VERSION, assess_plan, load_config, score_from_criteria, write_outputs  # pipeline
from .judging import PROMPT_VERSION  # prompt version for cache keys
from .checks import run_checks  # deterministic checks
from .adapter import plan_units  # plan units
from . import cpu_cli  # CPU-engine commands

ROOT = Path(__file__).resolve().parent.parent  # project root


def code_hash() -> str:
    """sha256 over every pda/*.py file and config file (freezes the code version)."""
    h = hashlib.sha256()  # running hash
    for p in sorted(list((ROOT / "pda").glob("*.py")) + list((ROOT / "config").glob("*"))):  # stable order
        h.update(p.name.encode())  # file name
        h.update(p.read_bytes())  # file content
    return "sha256:" + h.hexdigest()  # hex digest


def _dataset(cfg, base):
    """Load the configured dataset."""
    return load_dataset(cfg["dataset"], str(base / cfg["dataset"]["root"]))  # validated records


def _clients(cfg, base, ds, names=None, replay_only=False):
    """Build cached clients for the configured judges (optionally a subset)."""
    specs = [j for j in cfg["judges"] if not names or j["name"] in names]  # chosen judges
    versions = {"prompt": PROMPT_VERSION, "pipeline": PIPELINE_VERSION, "rubric_sha256": ds.rubric.sha256}  # enter cache keys
    return [CachedClient(make_client(s), str(base / cfg["run"]["cache_dir"]), versions, replay_only) for s in specs]  # wrapped clients


def _pick_version(ds, plan_id, version):
    """Resolve the plan version (required when several are loaded)."""
    vs = ds.plan_versions(plan_id)  # loaded versions
    if version:  # explicit
        if version not in vs:  # unknown
            sys.exit(f"version {version} of {plan_id} not loaded; have {vs}")  # clear error
        return version  # ok
    if len(vs) != 1:  # ambiguous
        sys.exit(f"{plan_id} has versions {vs}; pass --version")  # clear error
    return vs[0]  # the only one


def cmd_validate(args, cfg, base):
    """Print counts and quarantine list; non-zero exit if anything was quarantined."""
    ds = _dataset(cfg, base)  # load
    print(json.dumps({"rubric_version": ds.rubric.version, "domains": len(ds.rubric.domains), "criteria": len(ds.rubric.criteria), "total_weight": float(ds.rubric.total_weight), "plans": {f"{p}@{v}": sorted(l) for (p, v), l in sorted(ds.plans.items())}, "plan_links": len(ds.plan_links), "inventory": len(ds.inventory), "facilities": len(ds.facilities), "sub_assets": len(ds.sub_assets), "score_assets": len(ds.scores), "quarantine": ds.quarantine}, indent=1, ensure_ascii=False))  # audit summary
    return 1 if ds.quarantine else 0  # exit code


def cmd_check(args, cfg, base):
    """Deterministic checks for one plan."""
    ds = _dataset(cfg, base)  # load
    v = _pick_version(ds, args.plan, args.version)  # version
    langs = ds.plans[(args.plan, v)]  # language versions
    lang = "en" if "en" in langs else sorted(langs)[0]  # primary
    other = next((l for l in sorted(langs) if l != lang), None)  # other language
    f = run_checks(langs[lang]["plan"], plan_units(langs[lang]["plan"]), plan_units(langs[other]["plan"]) if other else None, ds.links_for(args.plan, v), ds, datetime.fromisoformat(cfg["run"]["evaluation_time"]))  # checks
    print(json.dumps({k: f[k] for k in ("found_fails", "caps", "deterministic_scores", "facility_flags", "facility_claims", "review_flags", "relied_on_facilities", "bilingual")}, indent=1, ensure_ascii=False, default=str))  # summary
    return 0  # ok


def cmd_worked(args, cfg, base):
    """Reproduce the worked example from the REFERENCE criterion scores (no models)."""
    ds = _dataset(cfg, base)  # load
    ref = json.loads((base / cfg["dataset"]["root"] / "reference" / "PLN-WTR-001_reference_scores.json").read_text(encoding="utf-8"))  # reference fixture
    scores = {c["id"]: c["score"] for c in ref["criteria"]}  # reference marks
    langs = ds.plans[("PLN-WTR-001", ref["plan_version"])]  # plan
    f = run_checks(langs["en"]["plan"], plan_units(langs["en"]["plan"]), plan_units(langs["ar"]["plan"]), ds.links_for("PLN-WTR-001", ref["plan_version"]), ds, datetime.fromisoformat(cfg["run"]["evaluation_time"]))  # live facility check
    res = score_from_criteria(ds.rubric, scores, [], f["facility_flags"])  # arithmetic + verdict
    print(json.dumps({"domain_scores": res["domain_scores"], "total": res["total"], "weight_scored_4_pct": res["weight_scored_4_pct"], "facility_flags": f["facility_flags"], "verdict": res["verdict"], "conditions": [c["criterion"] for c in res["conditions"]]}, indent=1))  # report
    return 0  # ok


def cmd_score(args, cfg, base):
    """Full pipeline for one plan version."""
    ds = _dataset(cfg, base)  # load
    v = _pick_version(ds, args.plan, args.version)  # version
    clients = _clients(cfg, base, ds, args.judges, args.replay_only)  # judges
    card, status = assess_plan(ds, cfg, base, args.plan, v, clients)  # run
    out = Path(args.out) if args.out else base / cfg["run"]["output_dir"]  # output folder
    for p in write_outputs(card, status, str(out)):  # write files
        print(p)  # show paths
    if card:  # complete
        print(json.dumps({"total": card["total"], "verdict_proposed": card["verdict_proposed"], "automatic_fails": card["automatic_fails"], "facility_flags": card["facility_flags"], "calls": status["calls"]}, indent=1))  # summary
    else:  # incomplete
        print(json.dumps({"status": "incomplete", "criteria": status["incomplete_criteria"], "bounds": status["total_bounds"]}, indent=1))  # summary
    return 0 if card else 2  # exit 2 = incomplete


def _run_set(ds, cfg, base, clients, items, out_dir):
    """Score (plan_id, version) items; return {item: (card, status)}."""
    res = {}  # results
    for pid, v in items:  # each plan
        card, status = assess_plan(ds, cfg, base, pid, v, clients)  # pipeline
        write_outputs(card, status, out_dir)  # persist
        res[(pid, v)] = (card, status)  # keep
        print(f"{pid}@{v}: {card['verdict_proposed'] + ' ' + str(card['total']) if card else 'INCOMPLETE'}", flush=True)  # progress
    return res  # dict


def _gold_rows(gold, results):
    """Rows for evaluation.evaluate from gold labels and system results."""
    rows = []  # one per plan
    for (pid, v), (card, status) in results.items():  # each scored plan
        lab = gold.label(pid)  # guarded label access
        sys_scores = {c["id"]: c["score_exact"] for c in (card["criteria"] if card else status["partial_criteria"])}  # exact system marks
        rows.append({"plan_id": pid, "human_scores": lab["scores"], "system_scores": sys_scores, "human_verdict": lab["verdict"], "system_verdict": card["verdict_proposed"] if card else "incomplete", "human_total": lab["total"], "system_total": card["total"] if card else None, "human_auto_fails": [a["criterion"] for a in lab["automatic_fails"]], "system_auto_fails": [a["criterion"] for a in card["automatic_fails"]] if card else []})  # row
    return rows  # list


def _defect_report(ds, base, cfg, results):
    """Binding planted-defect expectations vs system output."""
    exp = json.loads((base / cfg["dataset"]["root"] / "defects" / "expected_results.json").read_text(encoding="utf-8"))  # expectations
    rep = []  # one entry per defect
    for d in exp["defects"]:  # each defect
        card, _ = results.get((d["plan_id"], d["plan_version"]), (None, None))  # system output
        if card is None:  # not scored or incomplete
            rep.append({"id": d["id"], "expected": d["expected_result"], "ok": None})  # unknown
            continue  # next
        crit = {c["id"]: c for c in card["criteria"]}  # by ID
        af = {a["criterion"] for a in card["automatic_fails"]}  # fails
        if d["expected_result_type"] == "automatic_fail":  # e.g. 3.2 automatic fail
            ok = d["criterion"] in af  # must be present
        elif d["expected_result_type"] == "max_score":  # e.g. 4.3 <= 1
            ok = crit[d["criterion"]]["score_exact"] <= d["max_score"]  # ceiling
        else:  # facility flag + cap
            ok = bool(card["facility_flags"]) and card["verdict_proposed"] != "Pass"  # flag and not Pass
        rep.append({"id": d["id"], "expected": d["expected_result"], "ok": ok, "verdict": card["verdict_proposed"], "auto_fails": sorted(af), "score": crit[d["criterion"]]["score_exact"] if d.get("criterion") else None})  # entry
    return rep  # list


def cmd_dev_eval(args, cfg, base):
    """Score development material and append an experiment record."""
    ds = _dataset(cfg, base)  # load
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))  # locked labels inaccessible
    items = []  # what to score
    if "gold" in args.sets:  # development gold half
        items += [(pid, gold.label(pid)["plan_version"]) for pid in gold.ids("development")]  # dev plans
    if "reference" in args.sets:  # worked example
        items.append(("PLN-WTR-001", "0.9-review"))  # reference plan
    if "defects" in args.sets:  # planted defects + their Pass baseline
        items += [("PLN-HEAT-002", "1.2")] + [("PLN-HEAT-002", f"1.2-D{i:02d}") for i in range(1, 11)]  # 11 items
    clients = _clients(cfg, base, ds, args.judges, args.replay_only)  # judges
    out_dir = str(ROOT / "runs" / "dev" / args.tag)  # per-experiment outputs
    results = _run_set(ds, cfg, base, clients, items, out_dir)  # score everything
    gold_res = {k: v for k, v in results.items() if k[0] in gold.split["development"]}  # gold subset
    rows = _gold_rows(gold, gold_res)  # evaluation rows
    metrics = evaluate(rows, ds.rubric) if rows else None  # metrics on dev gold
    ref = results.get(("PLN-WTR-001", "0.9-review"))  # worked example run
    record = {  # experiment log entry
        "tag": args.tag, "hypothesis": args.hypothesis, "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # identity
        "code_sha256": code_hash(), "config": {k: cfg[k] for k in ("retrieval", "judging", "facts")}, "judges": [c.describe() for c in clients],  # configuration
        "sets": args.sets, "metrics_dev_gold": metrics, "always_refused_baseline": always_refused_baseline(rows) if rows else None,  # metrics
        "defects": _defect_report(ds, base, cfg, results) if "defects" in args.sets else None,  # binding defect checks
        "reference": {"total": ref[0]["total"], "verdict": ref[0]["verdict_proposed"], "facility_flags": ref[0]["facility_flags"]} if ref and ref[0] else None,  # worked example
        "calls": {f"{p}@{v}": s["calls"] for (p, v), (_, s) in results.items()},  # cost drivers
    }
    log = ROOT / "experiments" / "results.jsonl"  # machine-readable log
    log.parent.mkdir(exist_ok=True)  # create folder
    with open(log, "a", encoding="utf-8") as f:  # append
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")  # one line per experiment
    print(json.dumps({k: record[k] for k in ("tag", "reference", "defects")}, indent=1, default=str))  # summary
    if metrics:  # gold summary
        print(json.dumps({k: metrics[k] for k in ("pooled", "confusion", "false_pass", "over_strict", "verdict_exact", "total_mae", "auto_fail", "coverage")}, indent=1, default=str))  # key metrics
    return 0  # ok


def cmd_freeze(args, cfg, base):
    """Write the frozen manifest (code+config hash, judges, selected dev experiment) before opening the holdout."""
    out = Path(args.out)  # manifest path
    if out.exists():  # never silently overwrite a freeze
        sys.exit(f"{out} exists; a freeze is final (delete it deliberately to re-freeze, and disclose that)")  # protect the record
    man = {"code_sha256": code_hash(), "judges": args.judges or [j["name"] for j in cfg["judges"]], "selected_experiment": args.selected, "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}  # manifest
    out.write_text(json.dumps(man, indent=1), encoding="utf-8")  # write
    print(out)  # path
    return 0  # ok


def cmd_final_eval(args, cfg, base):
    """Score the locked half ONCE with a frozen manifest (config + code hash must match)."""
    man = json.loads(Path(args.frozen_manifest).read_text(encoding="utf-8"))  # frozen manifest
    if man["code_sha256"] != code_hash():  # code changed since freezing
        sys.exit("code/config changed since the manifest was frozen; refusing to consume the holdout")  # protect the holdout
    ds = _dataset(cfg, base)  # load
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"), allow_locked=True)  # holdout unlocked here only
    items = [(pid, gold.label(pid)["plan_version"]) for pid in gold.ids("locked")]  # locked plans
    clients = _clients(cfg, base, ds, man.get("judges"), args.replay_only)  # frozen judges
    results = _run_set(ds, cfg, base, clients, items, str(ROOT / "runs" / "final"))  # score
    rows = _gold_rows(gold, results)  # rows
    metrics = evaluate(rows, ds.rubric)  # metrics
    out = {"manifest": man, "metrics": metrics, "always_refused_baseline": always_refused_baseline(rows), "per_plan": [{k: r[k] for k in ("plan_id", "human_verdict", "system_verdict", "human_total", "system_total", "human_auto_fails", "system_auto_fails")} for r in rows]}  # report
    p = ROOT / "runs" / "final" / "final_evaluation.json"  # output path
    p.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")  # write
    print(p)  # path
    return 0  # ok


def main(argv=None) -> int:
    """Parse arguments and dispatch."""
    ap = argparse.ArgumentParser(prog="pda", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # top-level parser
    ap.add_argument("--config", default=str(ROOT / "config" / "default.toml"))  # config path
    sub = ap.add_subparsers(dest="cmd", required=True)  # commands
    sub.add_parser("validate-data")  # no options
    for name in ("check", "score"):  # commands taking a plan
        p = sub.add_parser(name)  # parser
        p.add_argument("plan")  # plan ID
        p.add_argument("--version")  # optional version
        if name == "score":  # model options
            p.add_argument("--judges", type=lambda s: s.split(","))  # subset of judges
            p.add_argument("--replay-only", action="store_true")  # cache only
            p.add_argument("--out")  # output folder
    sub.add_parser("worked-example")  # no options
    p = sub.add_parser("dev-eval")  # development evaluation
    p.add_argument("--tag", required=True)  # experiment name
    p.add_argument("--hypothesis", default="")  # what is being tested
    p.add_argument("--sets", type=lambda s: s.split(","), default=["gold", "reference", "defects"])  # which material
    p.add_argument("--judges", type=lambda s: s.split(","))  # subset of judges
    p.add_argument("--replay-only", action="store_true")  # cache only
    p = sub.add_parser("freeze")  # freeze configuration before the holdout
    p.add_argument("--out", default=str(ROOT / "experiments" / "frozen.json"))  # manifest path
    p.add_argument("--selected", required=True)  # tag of the chosen dev experiment
    p.add_argument("--judges", type=lambda s: s.split(","))  # frozen judge subset
    p = sub.add_parser("final-eval")  # locked-half evaluation
    p.add_argument("--frozen-manifest", required=True)  # manifest with code hash
    p.add_argument("--replay-only", action="store_true")  # cache only
    cpu_cli.add_parsers(sub)  # CPU-engine commands (no model clients, no network)
    args = ap.parse_args(argv)  # parse
    cfg, base = load_config(args.config)  # configuration
    return ({"validate-data": cmd_validate, "check": cmd_check, "worked-example": cmd_worked, "score": cmd_score, "dev-eval": cmd_dev_eval, "freeze": cmd_freeze, "final-eval": cmd_final_eval} | cpu_cli.COMMANDS)[args.cmd](args, cfg, base)  # dispatch
