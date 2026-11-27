"""CPU-engine commands for `python -m pda` (no credentials, no model calls,
no network: nothing here constructs a model client).

    cpu-cv          grouped development validation of CONFIGS (or --configs)
    cpu-train       fit the selected configuration on all development groups;
                    write artifacts/cpu/<name>/model.joblib + manifest.json
                    (--exclude-group G: prepared held-out artifact
                    artifacts/cpu/<name>__excl-G/, e.g. the demo's water-excluded artifact)
    cpu-score PLAN  Draft assessment of one plan version
                    (--holdout-group G refits in memory without group G, so a
                    development plan can be assessed by a model that never saw it)
    cpu-robustness  defects + controlled mutations on development lineages
    cpu-freeze      write experiments/cpu_frozen.json (code + artifact hashes)
    cpu-final-eval  score the LOCKED half once with the frozen artifact
    cpu-posthoc-eval  a LATER frozen engine on the consumed locked half, once,
                    labelled post-hoc (runs/cpu_posthoc/<engine>/)
    review RECORD   human review: --reviewer NAME, --override CID=SCORE::reason,
                    --dismiss-fail CID::reason, --final-verdict (person only)
    report RECORD   static bilingual (EN/AR) HTML report
    demo            one-command assessment demonstration of the
                    selected configuration ([cpu].selected) with its prepared
                    water-excluded artifact (writes results/water_plan_demo/)
    validate-output RECORD...  experimental-schema validity, official-schema
                    validity and competition eligibility, reported separately;
                    every quote re-verified against the plan text
"""

import json  # outputs
import platform  # environment record
import sys  # exit
import time  # runtime
from datetime import datetime, timezone  # manifest timestamps (never used in scoring)
from pathlib import Path  # paths

ROOT = Path(__file__).resolve().parent.parent  # project root


def _env(cfg, base, allow_locked=False, labels=True):
    """Dataset + guarded gold store + experiment environment.
    labels=False (cpu-1.0 inference path): no gold file is opened at all."""
    from .adapter import load_dataset  # data boundary
    from .cpu_experiments import Env  # environment
    from .evaluation import GoldStore  # guarded labels

    ds = load_dataset(cfg["dataset"], str(base / cfg["dataset"]["root"]))  # validated records
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"), allow_locked=allow_locked) if labels else None  # labels behind the split guard (never loaded for plain inference)
    return Env(ds, cfg, base, gold, ROOT)  # environment


def _pr(d: dict) -> str:
    """'precision/recall' with two decimals ('-' when undefined)."""
    f = lambda v: "-" if v is None else f"{v:.2f}"  # format one rate
    return f"{f(d['precision'])}/{f(d['recall'])}"  # pair


def cmd_cpu_cv(args, cfg, base):
    """Run configurations; print a comparison table; append the experiment log."""
    from .cpu_experiments import BY_NAME, CONFIGS, run_config, select  # experiments

    env = _env(cfg, base)  # environment (development only)
    confs = [BY_NAME[n] for n in args.configs] if args.configs else CONFIGS  # chosen configurations
    sums = []  # summaries
    log = ROOT / "experiments" / "cpu_results.jsonl"  # machine-readable log
    log.parent.mkdir(exist_ok=True)  # folder
    for c in confs:  # each configuration
        prev = ROOT / "runs" / "cpu_dev" / __import__("pda.cpu_model", fromlist=["CPU_ENGINE_VERSION"]).CPU_ENGINE_VERSION / c["name"] / "summary.json"  # saved result of this configuration
        if getattr(args, "resume", False) and prev.exists() and json.loads(prev.read_text(encoding="utf-8")).get("code_sha256") == _code_hash() and (not args.robustness or "robustness_ok" in json.loads(prev.read_text(encoding="utf-8"))):  # same code, same scope: safe to reuse after an interruption
            s = json.loads(prev.read_text(encoding="utf-8"))  # completed earlier
            print(f"{c['name']:<22} reused (same code hash)", flush=True)  # visible
            sums.append(s)  # keep
            continue  # next configuration
        s = run_config(env, c, robustness=args.robustness)  # grouped validation + defects (+ controlled edits)
        s["tag"], s["timestamp_utc"] = args.tag, datetime.now(timezone.utc).isoformat(timespec="seconds")  # identity
        with open(log, "a", encoding="utf-8") as f:  # append one line
            f.write(json.dumps({k: v for k, v in s.items() if k not in ("per_criterion", "eval_rows", "counterfactual")}, ensure_ascii=False, default=str) + "\n")  # summary (per-criterion, per-plan rows and C1 provenance stay in runs/cpu_dev)
        sums.append(s)  # keep
        p, fp = s["pooled"], s["false_pass"]  # shorthand
        print(f"{c['name']:<22} rob={s.get('robustness_ok', '-')}/{s.get('robustness_n', '-')} qwk={p['qwk']:.3f} exact={p['exact']:.3f} w1={p['within_one']:.3f} mae={p['mae']:.3f} | model-only qwk={s['model_only']['qwk']:.3f} | totalMAE={s['total_mae']:.2f} verdict={s['verdict_exact']['count']}/{s['verdict_exact']['n']} FP={fp['count']} strict={s['over_strict']['count']} AF tp/sys/hum={s['auto_fail']['tp']}/{s['auto_fail']['system']}/{s['auto_fail']['human']} defects={s['defects_met']}/11 r4={s.get('r4_ok', '-')}/{s.get('r4_n', '-')} low(P/R)={_pr(s['v6_diagnostics']['low_final'])} four(P/R)={_pr(s['v6_diagnostics']['four_final'])} t={s['runtime_s']}s rss={s['peak_rss_mb']}MB", flush=True)  # one line
    if not args.configs:  # full comparison: apply the declared rule
        from .cpu_experiments import select_pareto  # cpu-0.4 rule (gate + Pareto vs the matched control)

        best = select_pareto(sums) if any(s["config"]["name"] == "v3-ord-C0.1" for s in sums) else select(sums)  # selection
        print("selected by the declared rule:", best["config"]["name"], json.dumps(best.get("pareto", {})))  # result
    if getattr(args, "nested", False):  # nested grouped evaluation of the selection procedure
        from .cpu_experiments import nested_outer  # outer/inner LOGO

        v6 = any(c["name"].startswith("v6-") for c in confs)  # cpu-0.6 run: nest the single-model candidates with the QWK inner rule
        cands = [c for c in confs if not c.get("ablation") and c.get("model") != "panel"] if v6 else confs  # diagnostics and panels are not selection candidates
        nest = nested_outer(env, cands, rule="qwk" if v6 else "total_mae")  # run
        (ROOT / "runs" / "cpu_dev").mkdir(parents=True, exist_ok=True)  # folder
        from .cpu_model import CPU_ENGINE_VERSION  # engine version

        (ROOT / "runs" / "cpu_dev" / f"nested_{CPU_ENGINE_VERSION}.json").write_text(json.dumps(nest, indent=1, default=str), encoding="utf-8")  # saved
        print("nested outer:", json.dumps({"chosen": nest["chosen_per_outer_fold"], "qwk": nest["outer"]["pooled"]["qwk"], "total_mae": nest["outer"]["total_mae"], "verdicts": nest["outer"]["verdict_exact"], "fp": nest["outer"]["false_pass"]["count"]}, default=str))  # summary
    from .cpu_experiments import E50, select_e50  # the final two-challenger comparison

    if [c["name"] for c in confs] == E50:  # exactly the declared E50 set: apply its rule
        dec = select_e50(sums, env.ds.rubric, nest if getattr(args, "nested", False) else None)  # declared rule (nested check needs --nested)
        from .cpu_model import CPU_ENGINE_VERSION  # engine version

        out = ROOT / "runs" / "cpu_dev" / CPU_ENGINE_VERSION / "e50_decision.json"  # decision record
        out.parent.mkdir(parents=True, exist_ok=True)  # folder
        out.write_text(json.dumps(dec, indent=1, default=str), encoding="utf-8")  # saved with reasons
        print("E50 decision:", dec["chosen"], json.dumps({n: {k: r[k] for k in ("gate_ok", "loo_ok", "nested_ok", "adopt")} | {"benefit": r["all_plans"]["benefit"], "no_hidden_cost": r["all_plans"]["no_hidden_cost"]} for n, r in dec["per_challenger"].items()}))  # summary
    if any(c["name"] == "v6-xp" for c in confs) and any(c["name"] == "v3-ord-C0.1" for c in confs):  # cpu-0.6 comparison: declared v6 policy
        from .cpu_experiments import select_v6  # MODEL_RESEARCH_PLAN.md section 5
        from .cpu_model import CPU_ENGINE_VERSION  # engine version

        dec = select_v6(sums, env.ds.rubric)  # decision with evidence
        out = ROOT / "runs" / "cpu_dev" / CPU_ENGINE_VERSION / f"v6_decision_{args.tag or 'run'}.json"  # decision record per tagged run
        out.parent.mkdir(parents=True, exist_ok=True)  # folder
        out.write_text(json.dumps(dec, indent=1, default=str), encoding="utf-8")  # saved
        print("v6 decision: reference", dec["reference"], "| single", dec["single_champion"], "| panel", dec.get("panel_champion"), "|", json.dumps({n: {"adopt": r["adopt"], "failed": [k for k, v in {**r["gates"], **r["conditions"]}.items() if not v]} for n, r in {**dec["arms"], **dec.get("panels", {})}.items()}))  # summary
    return 0  # ok


def _code_hash():
    """Code + config hash shared with the LLM path's freeze."""
    from .cli import code_hash  # same definition

    return code_hash()  # hash


def _sha(path) -> str:
    """sha256 of a file."""
    from .adapter import sha256_file  # shared helper

    return sha256_file(path)  # 'sha256:...'


def cmd_cpu_train(args, cfg, base):
    """Fit the selected configuration on every development group and save it."""
    import joblib  # model persistence (BSD-3, installed with scikit-learn)
    import numpy  # versions
    import sklearn  # versions

    from .cpu_experiments import BY_NAME  # configurations
    from .cpu_model import CPU_ENGINE_VERSION, fit_full, sha  # engine
    from .evidence import EVIDENCE_VERSION  # versions
    from .features import FEATURE_VERSION  # versions

    name = args.model or cfg["cpu"]["selected"]  # configuration name
    conf = BY_NAME[name]  # configuration
    env = _env(cfg, base)  # development environment
    excl = getattr(args, "exclude_group", None)  # cpu-1.1: a prepared held-out artifact (e.g. the water-excluded demo artifact)
    if excl and excl not in env.labels:  # unknown group
        sys.exit(f"{excl} is not a labelled development group")  # clear error
    if excl:  # train without that group: its labels never reach this artifact
        env.labels = {p: l for p, l in env.labels.items() if p != excl}  # remaining groups only
    t0 = time.perf_counter()  # runtime
    model = fit_full(env.dev_rows(conf.get("mode", cfg["cpu"]["region_mode"])), env.labels, conf)  # fit on all (remaining) development groups
    out = base / cfg["cpu"]["artifact_dir"] / (demo_artifact_name(name, excl) if excl else name)  # artifact folder (distinct identity for a held-out artifact)
    out.mkdir(parents=True, exist_ok=True)  # create
    joblib.dump(model, out / "model.joblib")  # estimator (local file, produced here)
    man = {  # provenance manifest
        "config": conf, "engine": CPU_ENGINE_VERSION, "feature_version": FEATURE_VERSION, "evidence_version": EVIDENCE_VERSION,  # versions
        "training_groups": sorted(env.labels), "label_sources": {p: l["source"] for p, l in env.labels.items()}, "labels_sha": sha({p: l["scores"] for p, l in env.labels.items()}),  # data
        "n_training_rows": sum(1 for p in env.labels for r in env.dev_rows(conf.get("mode", cfg["cpu"]["region_mode"]))[p]["rows"] if r["det"] is None),  # rows the estimator saw
        "artifact_sha256": _sha(out / "model.joblib"), "code_sha256": _code_hash(), "rubric_sha256": env.ds.rubric.sha256,  # hashes
        "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": numpy.__version__, "fit_seconds": round(time.perf_counter() - t0, 2),  # environment
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # provenance only
        "excluded_groups": [excl] if excl else [],  # groups whose labels this artifact never saw
        "purpose": f"held-out artifact: {excl} excluded (demonstration of that plan; NOT independent validation, the plan informed development)" if excl else "production artifact: every permitted development group",  # identity
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")  # write
    print(out / "model.joblib")  # path
    print(json.dumps({k: man[k] for k in ("config", "training_groups", "n_training_rows", "artifact_sha256", "fit_seconds")}, indent=1, default=str))  # summary
    return 0  # ok


def load_artifact(cfg, base, name):
    """(model, manifest) after checking the artifact hash and engine versions."""
    import joblib  # persistence

    from .cpu_model import CPU_ENGINE_VERSION  # versions
    from .features import FEATURE_VERSION  # versions

    d = base / cfg["cpu"]["artifact_dir"] / name  # folder
    if not (d / "manifest.json").exists():  # not trained yet
        sys.exit(f"no CPU artifact at {d}; run `python -m pda cpu-train` first")  # clear error
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))  # manifest
    if _sha(d / "model.joblib") != man["artifact_sha256"]:  # tampered or replaced file
        sys.exit("CPU artifact hash does not match its manifest; refusing to load")  # never load an unverified pickle
    if man["engine"] != CPU_ENGINE_VERSION or man["feature_version"] != FEATURE_VERSION:  # stale artifact
        sys.exit(f"artifact built for {man['engine']}/{man['feature_version']}; current {CPU_ENGINE_VERSION}/{FEATURE_VERSION}: retrain")  # clear error
    return joblib.load(d / "model.joblib"), man  # verified model


def _meta(man: dict, extra=None) -> dict:
    """Estimator description for an assessment record."""
    m = {"method": "cpu: deterministic checks + evidence facets + " + man["config"]["model"], "configuration": man["config"]["name"], "engine": man["engine"], "feature_version": man["feature_version"], "evidence_version": man["evidence_version"], "artifact_sha256": man["artifact_sha256"], "training_groups": man["training_groups"], "excluded_groups": man.get("excluded_groups", []), "family": None, "local": True, "uncertainty": "raw class probabilities are not calibrated confidence; development grouped-CV metrics are in EXPERIMENTS.md"}  # description
    return {**m, **(extra or {})}  # merged


def competition_blockers(base) -> list:
    """Unconfirmed items of config/competition_eligibility.json (cpu-0.9).

    An item counts only with status 'confirmed' AND a non-empty source; a
    developer note or unsent draft is not confirmation.  Returns readable
    reasons (empty list = eligible to attempt a competition run)."""
    p = Path(__file__).resolve().parent.parent / "config" / "competition_eligibility.json"  # eligibility record
    data = json.loads(p.read_text(encoding="utf-8"))  # items
    out = [f"{k} ({v.get('question', '')})" for k, v in data.items() if isinstance(v, dict) and "status" in v and not (v.get("status") == "confirmed" and v.get("source"))]  # unconfirmed decisions
    out += [f"family alias {k} unresolved" for k, v in data.get("family_aliases", {}).items() if not k.startswith("_") and not v]  # unknown drafting families cannot be excluded
    return out  # reasons (empty = may attempt a competition run)


def eligible_judges(drafted_by, judge_lineages: list, aliases: dict) -> dict:
    """Drafting-family exclusion BEFORE counting judges (brief: the drafting family
    may not judge; at least two independent families must remain).

    drafted_by: the plan's `drafted_by_model` (or None); judge_lineages: the real
    developer lineage of each judge; aliases: family label -> lineage (None =
    unresolved).  Returns {"eligible", "excluded", "unresolved", "enough"}.  An
    unresolved label never means 'safe to judge': the result is not enough."""
    if drafted_by is not None and not aliases.get(drafted_by):  # unknown drafting family
        return {"eligible": [], "excluded": [], "unresolved": drafted_by, "enough": False}  # cannot certify independence
    lineage = aliases.get(drafted_by) if drafted_by else None  # drafting lineage, if any
    keep = [j for j in judge_lineages if j != lineage]  # exclude the drafting family
    return {"eligible": keep, "excluded": [j for j in judge_lineages if j == lineage], "unresolved": None, "enough": len(set(keep)) >= 2}  # at least two independent lineages


def cmd_cpu_score(args, cfg, base):
    """Draft assessment of one plan version."""
    from .cli import _pick_version  # version resolution
    from .cpu_experiments import BY_NAME, assessment  # assessment builder
    from .cpu_model import fit_full  # in-memory refit

    if getattr(args, "competition", False):  # cpu-0.9 strict competition invocation: never falls back silently
        missing = competition_blockers(base)  # unconfirmed eligibility evidence
        if missing:  # refuse with the exact reasons
            sys.exit("competition run refused: eligibility evidence unconfirmed -> " + "; ".join(missing) + " (experimental runs remain available without --competition)")  # nonzero exit
    name = args.model or cfg["cpu"]["selected"]  # configuration
    prepared = base / cfg["cpu"]["artifact_dir"] / demo_artifact_name(name, args.holdout_group) / "manifest.json" if args.holdout_group else None  # cpu-1.1 prepared held-out artifact, if built
    env = _env(cfg, base, labels=bool(args.holdout_group) and not (prepared is not None and prepared.exists()))  # labels only for an in-memory held-out refit; plain or prepared inference never opens the gold file
    v = _pick_version(env.ds, args.plan, args.version)  # version
    if prepared is not None and prepared.exists():  # load it: no silent retraining
        model, man = load_artifact(cfg, base, demo_artifact_name(name, args.holdout_group))  # verified held-out artifact
        if args.holdout_group in man["training_groups"]:  # contaminated
            sys.exit(f"prepared artifact {demo_artifact_name(name, args.holdout_group)} was trained on {args.holdout_group}; refusing")  # loud
        conf, meta = man["config"], _meta(man)  # its configuration and identity
    else:  # production artifact
        model, man = load_artifact(cfg, base, name)  # verified artifact
        conf = man["config"]  # its configuration
        meta = _meta(man, {"plan_in_training_groups": args.plan in man["training_groups"]})  # description (in-sample when the plan trained it)
    if args.holdout_group and (prepared is None or not prepared.exists()):  # no prepared artifact: refit without one development group (stated in the record)
        if args.holdout_group not in env.labels:  # unknown group
            sys.exit(f"{args.holdout_group} is not a labelled development group")  # clear error
        labels = {p: l for p, l in env.labels.items() if p != args.holdout_group}  # remaining groups
        rows = env.dev_rows(conf.get("mode", cfg["cpu"]["region_mode"]))  # features
        model = fit_full(rows, labels, conf)  # in-memory fit, not saved
        meta = _meta(man, {"artifact_sha256": man["artifact_sha256"], "refit_in_memory_excluding_group": args.holdout_group, "training_groups": sorted(labels)})  # provenance
    if meta.get("plan_in_training_groups"):  # in-sample scoring is never presented as held-out performance
        print(f"WARNING: {args.plan} is one of this artifact's training groups: in-sample assessment, not held-out performance (use --holdout-group {args.plan})", file=sys.stderr)  # visible
    prec = env.rows(args.plan, v, conf.get("mode", cfg["cpu"]["region_mode"]))  # features
    card = assessment(env, prec, model, conf, meta)  # assessment record
    out = Path(args.out) if args.out else base / cfg["cpu"]["output_dir"]  # folder
    out.mkdir(parents=True, exist_ok=True)  # create
    stem = f"{args.plan}_{v}" + (f".holdout-{args.holdout_group}" if args.holdout_group else "") + (".panel" if conf.get("model") == "panel" else "")  # file stem (panel outputs never overwrite the selected outputs)
    p = out / f"{stem}.assessment.json"  # path
    p.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")  # write
    print(p)  # path
    print(json.dumps({"total": card["total"], "verdict_proposed": card["verdict_proposed"], "automatic_fails": card["automatic_fails"], "facility_flags": len(card["facility_flags"]), "evidence_coverage": card["evidence_coverage"], "official_scorecard": False, "schema_errors": card["scorecard_schema_check"]["errors"]}, indent=1, ensure_ascii=False))  # summary
    return 0  # ok


def cmd_cpu_robustness(args, cfg, base):
    """Planted defects and controlled one-change mutations (development lineages only)."""
    from .mutations import robustness_report  # mutation suite

    env = _env(cfg, base)  # development environment
    name = args.model or cfg["cpu"]["selected"]  # configuration
    rep = robustness_report(env, name)  # run
    from .cpu_model import CPU_ENGINE_VERSION  # engine version (output folder)

    p = ROOT / "runs" / "cpu_dev" / CPU_ENGINE_VERSION / name / "robustness.json"  # output
    p.parent.mkdir(parents=True, exist_ok=True)  # folder
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")  # write
    print(p)  # path
    print(json.dumps(rep["summary"], indent=1))  # summary
    return 0  # ok


def cmd_cpu_freeze(args, cfg, base):
    """Freeze code, configuration and artifact before opening the locked half."""
    out = Path(args.out)  # manifest path
    if out.exists():  # a freeze is final
        sys.exit(f"{out} exists; a freeze is final (delete it deliberately and disclose that to re-freeze)")  # protect the record
    name = args.model or cfg["cpu"]["selected"]  # configuration
    _, man = load_artifact(cfg, base, name)  # verified artifact
    if man["code_sha256"] != _code_hash():  # artifact trained with other code/config
        sys.exit("artifact was trained with different code/config; retrain before freezing")  # consistency
    frozen = {"type": "cpu_experimental", "configuration": name, "code_sha256": man["code_sha256"], "artifact_sha256": man["artifact_sha256"], "training_groups": man["training_groups"], "selected_from": args.selected_from, "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}  # manifest
    dm_path = base / cfg["cpu"]["artifact_dir"] / demo_artifact_name(name) / "manifest.json"  # cpu-1.1 prepared water-excluded artifact
    if dm_path.exists():  # freeze its identity too (both artifacts have explicit identities)
        _, dm = load_artifact(cfg, base, demo_artifact_name(name))  # verified
        if dm["code_sha256"] != _code_hash() or dm["config"]["name"] != name:  # trained with other code or configuration
            sys.exit("water-excluded artifact was trained with different code/config; retrain it before freezing")  # consistency
        frozen.update({"demo_artifact": demo_artifact_name(name), "demo_artifact_sha256": dm["artifact_sha256"], "demo_training_groups": dm["training_groups"], "demo_excluded_groups": dm.get("excluded_groups", [])})  # identity
    out.write_text(json.dumps(frozen, indent=1), encoding="utf-8")  # write
    print(out)  # path
    return 0  # ok


def cmd_cpu_final_eval(args, cfg, base):
    """Score the LOCKED half exactly once with the frozen CPU artifact."""
    return _locked_run(args, cfg, base, ROOT / "runs" / "cpu_final", "final_evaluation.json", "cpu_experimental; competition panel compliance unconfirmed")  # the one untouched holdout evaluation


def cmd_cpu_posthoc_eval(args, cfg, base):
    """Score the already-consumed locked half once with a LATER frozen engine.

    Output is labelled post-hoc: the engine was designed after the locked-half
    error analysis, so this is not an independent estimate.  It never touches
    runs/cpu_final (the original evaluation)."""
    from .cpu_model import CPU_ENGINE_VERSION  # engine version (output folder)

    status = f"POST-HOC on a consumed holdout (engine {CPU_ENGINE_VERSION} designed after the F1 locked-half error analysis; NOT an independent estimate); cpu_experimental; competition panel compliance unconfirmed"  # explicit label
    return _locked_run(args, cfg, base, ROOT / "runs" / "cpu_posthoc" / CPU_ENGINE_VERSION, "posthoc_evaluation.json", status)  # separate folder, once


def _locked_run(args, cfg, base, out_dir, report_name: str, status: str):
    """Shared one-shot locked-half scoring (frozen manifest, hashes checked)."""
    from .cpu_experiments import assessment  # assessment builder
    from .evaluation import always_refused_baseline, evaluate  # metrics

    man = json.loads(Path(args.frozen_manifest).read_text(encoding="utf-8"))  # frozen manifest
    if man["code_sha256"] != _code_hash():  # code or config changed since freezing
        sys.exit("code/config changed since the CPU manifest was frozen; refusing to consume the holdout")  # protect the holdout
    report = out_dir / report_name  # the one report for this folder
    if report.exists():  # each evaluation runs once
        sys.exit(f"{report} exists: the locked half has already been evaluated once" + ("" if "POST-HOC" not in status else " with this engine"))  # never re-run silently
    model, art = load_artifact(cfg, base, man["configuration"])  # verified artifact
    if art["artifact_sha256"] != man["artifact_sha256"]:  # artifact replaced after freezing
        sys.exit("artifact differs from the frozen one; refusing")  # protect the holdout
    env = _env(cfg, base, allow_locked=True)  # holdout unlocked here only
    conf = art["config"]  # frozen configuration
    t0 = time.perf_counter()  # runtime
    rows, cards = [], []  # evaluation rows and records
    out_dir.mkdir(parents=True, exist_ok=True)  # folder
    for pid in env.gold.ids("locked"):  # locked plans (features only; nothing is fitted here)
        lab = env.gold.label(pid)  # label (read only after the freeze)
        prec = env.rows(pid, lab["plan_version"], conf.get("mode", cfg["cpu"]["region_mode"]))  # features from the plan text
        card = assessment(env, prec, model, conf, _meta(art))  # frozen model
        (out_dir / f"{pid}_{lab['plan_version']}.assessment.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")  # record
        cards.append(card)  # keep
        rows.append({"plan_id": pid, "human_scores": lab["scores"], "system_scores": {c["id"]: c["score"] for c in card["criteria"]}, "human_verdict": lab["verdict"], "system_verdict": card["verdict_proposed"], "human_total": lab["total"], "system_total": card["total"], "human_auto_fails": [a["criterion"] for a in lab["automatic_fails"]], "system_auto_fails": [a["criterion"] for a in card["automatic_fails"]]})  # evaluation row
    metrics = evaluate(rows, env.ds.rubric)  # metrics
    rep = {"manifest": man, "status": status, "n_plans": len(rows), "metrics": metrics, "always_refused_baseline": always_refused_baseline(rows), "per_plan": [{k: r[k] for k in ("plan_id", "human_verdict", "system_verdict", "human_total", "system_total", "human_auto_fails", "system_auto_fails")} for r in rows], "evidence_coverage": {c["plan_id"]: c["evidence_coverage"] for c in cards}, "runtime_s": round(time.perf_counter() - t0, 2)}  # report
    report.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")  # written once
    print(report)  # path
    print(json.dumps({k: metrics[k] for k in ("pooled", "confusion", "false_pass", "over_strict", "verdict_exact", "total_mae", "auto_fail")}, indent=1, default=str))  # summary
    return 0  # ok


def _pairs(items, what: str) -> list:
    """Parse 'ID=VALUE::reason' or 'ID::reason' arguments."""
    out = []  # parsed tuples
    for it in items or []:  # each argument
        if "::" not in it:  # the reason is mandatory
            sys.exit(f"{what} {it!r}: add '::<reason>' (a reason is required)")  # clear error
        head, reason = it.split("::", 1)  # split once
        if what == "--override":  # 'CID=SCORE'
            cid, _, val = head.partition("=")  # split
            if not val.strip().isdigit():  # integer scores only
                sys.exit(f"--override {it!r}: expected CID=SCORE::reason")  # clear error
            out.append((cid.strip(), int(val), reason))  # tuple
        else:  # dismissal 'CID'
            out.append((head.strip(), reason))  # tuple
    return out  # list


def _conditions(items) -> list:
    """Parse "CID=OWNER@YYYY-MM-DD" (or "#N=OWNER@YYYY-MM-DD" by position) condition assignments."""
    out = []  # tuples
    for it in items or []:  # each argument
        cid, _, rest = it.partition("=")  # split
        owner, _, due = rest.rpartition("@")  # owner may contain spaces
        if not cid or not owner or not due:  # malformed
            sys.exit(f"--condition {it!r}: expected CID=OWNER@YYYY-MM-DD")  # clear error
        out.append((cid.strip(), owner.strip(), due.strip()))  # tuple
    return out  # list


def cmd_review(args, cfg, base):
    """Apply a named reviewer's overrides / dismissals / final verdict to a record."""
    from .adapter import load_dataset  # rubric and schemas
    from .review import ReviewError, apply_review, record_sha  # review step

    ds = load_dataset(cfg["dataset"], str(base / cfg["dataset"]["root"]))  # validated rubric + schemas
    src = Path(args.record)  # input record
    rec = json.loads(src.read_text(encoding="utf-8"))  # scorecard or CPU assessment
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")  # time of the human action (not used in scoring)
    try:  # invalid actions apply nothing
        out = apply_review(rec, ds.rubric, args.reviewer, _pairs(args.override, "--override"), _pairs(args.dismiss_fail, "--dismiss-fail"), args.final_verdict, at, cfg["run"].get("near_threshold_margin", 3), tuple(cfg["run"].get("facility_condition_criteria", ["8.4"])), _conditions(getattr(args, "condition", None)), bool(getattr(args, "signoff", False)))  # reviewed copy
    except ReviewError as exc:  # explain and stop
        sys.exit(f"review refused: {exc}")  # nothing written
    errs = sorted({e.message for e in ds.schemas["scorecard"].iter_errors(out)})  # official schema check
    out["scorecard_schema_check"] = {"valid": not errs, "errors": errs}  # recorded (CPU records keep the empty-judges error)
    dst = Path(args.out) if args.out else src.with_name(src.name.replace(".json", ".reviewed.json"))  # output path
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")  # reviewed record
    log = Path(args.audit_log) if getattr(args, "audit_log", None) else ROOT / "runs" / "review" / "review_log.jsonl"  # append-only audit log (the demo uses its own)
    log.parent.mkdir(parents=True, exist_ok=True)  # folder
    with open(log, "a", encoding="utf-8") as f:  # append
        f.write(json.dumps({"at": at, "reviewer": out["review"]["reviewer"], "input": str(src), "input_sha256": record_sha(rec), "output": str(dst), "output_sha256": record_sha(out), "actions": out["review"]["overrides"][len(rec.get("review", {}).get("overrides", [])):], "verdict_final": out["review"]["verdict_final"], "verdict_proposed_after_review": out["verdict_proposed"]}, ensure_ascii=False) + "\n")  # one line per review session
    print(dst)  # path
    print(json.dumps({"total": out["total"], "verdict_proposed": out["verdict_proposed"], "verdict_final": out["review"]["verdict_final"], "automatic_fails": [a["criterion"] if isinstance(a, dict) else a for a in out["automatic_fails"]], "schema_errors": errs}, indent=1))  # summary
    return 0  # ok


def cmd_report(args, cfg, base):
    """Write the static bilingual reviewer view (HTML) of a record."""
    from .adapter import load_dataset  # rubric
    from .review import render_report  # renderer

    ds = load_dataset(cfg["dataset"], str(base / cfg["dataset"]["root"]))  # validated rubric
    src = Path(args.record)  # input record
    page = render_report(json.loads(src.read_text(encoding="utf-8")), ds.rubric)  # HTML
    dst = Path(args.out) if args.out else src.with_suffix(".html")  # output path
    dst.write_text(page, encoding="utf-8")  # write
    print(dst)  # path
    return 0  # ok


DEMO_REVIEWER = "DEMO FIXTURE (not a real reviewer)"  # the demo never impersonates a person
DEMO_GROUP = "PLN-WTR-001"  # the water-failure plan (worked example)


def demo_artifact_name(selected: str, group: str = DEMO_GROUP) -> str:
    """Name of the prepared held-out artifact of a configuration (default: water-excluded)."""
    return f"{selected}__excl-{group}"  # e.g. v11b-strict__excl-PLN-WTR-001


def cmd_demo(args, cfg, base):
    """One-command offline experimental demonstration (no keys, no model
    service, no network, no training).

    It resolves the ONE canonical selected configuration ([cpu].selected),
    loads its prepared, hash-verified water-excluded artifact (never the v3
    legacy control, never a silent refit), and shows on the water-failure plan:
    the plan loaded; reference arithmetic (fixture); one criterion's anchors,
    judge score and verified evidence; the second-intake facility flag; the
    tanker-capacity discrepancy; domain totals and the proposed verdict;
    conditions and review flags; rejection of a fabricated quotation; a
    reasoned override and sign-off on a clearly labelled DEMO copy; and the
    exported record, report, transcript and provenance.  Every number printed
    comes from this run.  Writes only results/water_plan_demo/ (or --out)."""
    from fractions import Fraction  # exact reference marks

    from .adapter import sha256_file  # output hashes
    from .cli import code_hash  # code identity
    from .cpu_experiments import BY_NAME, assessment  # record builder
    from .cpu_model import CPU_ENGINE_VERSION, FAMILY  # engine identity
    from .pipeline import score_from_criteria  # rubric arithmetic
    from .records import ONE_FAMILY_STATEMENT, validate_record, verify_record_quotes  # record checks
    from .review import apply_review, record_sha, render_report  # review + report
    from .text import verify_quote  # quote validator

    sel = cfg["cpu"]["selected"]  # canonical selected configuration
    if sel not in BY_NAME or BY_NAME[sel].get("model") == "panel" or BY_NAME[sel].get("prior_mode") != "crossfit":  # the release is one strict single estimator
        sys.exit(f"[cpu].selected = {sel!r} is not a strict single-estimator configuration; refusing to run the release demo")  # never a silent legacy model
    out = Path(args.out) if getattr(args, "out", None) else ROOT / "results" / "water_plan_demo"  # demo output folder
    out.mkdir(parents=True, exist_ok=True)  # create
    lines = []  # transcript

    def say(s=""):  # print and keep
        print(s, flush=True)  # console
        lines.append(s)  # transcript

    model, man = load_artifact(cfg, base, demo_artifact_name(sel))  # prepared water-excluded artifact (hash-verified; no training here)
    if man["config"]["name"] != sel or DEMO_GROUP in man["training_groups"]:  # wrong or contaminated artifact
        sys.exit(f"demo artifact {demo_artifact_name(sel)} is not the water-excluded artifact of {sel}; refusing")  # loud
    prod = json.loads((base / cfg["cpu"]["artifact_dir"] / sel / "manifest.json").read_text(encoding="utf-8")) if (base / cfg["cpu"]["artifact_dir"] / sel / "manifest.json").exists() else None  # production artifact identity (display only)
    conf = man["config"]  # configuration
    env = _env(cfg, base, labels=False)  # inference environment: the gold file is never opened
    rub = env.ds.rubric  # rubric
    say("PLAN DESK ASSESSMENT - LIVE DEMONSTRATION")
    say(f"scoring model {sel}: an ordinal regression that learned how experts mark each criterion | version {CPU_ENGINE_VERSION}")
    say(f"model used here was trained on {len(man['training_groups'])} expert-marked plans ({', '.join(man['training_groups'])}); the water plan was left out so it is marked unseen (file {man['artifact_sha256'][:16]}...)")
    say(f"full model (all {len(prod['training_groups']) if prod else 0} plans, file {prod['artifact_sha256'][:16] if prod else 'not built'}...) is the one used for new plans; it is NOT used for the water plan")
    say(f"rubric {rub.version} {rub.sha256[:23]}... | code {code_hash()[:23]}...")
    say("Please note: " + ONE_FAMILY_STATEMENT)
    say(f"Honesty note: the model never saw the expert marks for {DEMO_GROUP}, but we studied this plan while building the rules, so this is a demonstration, not an independent test.")
    say()
    ref = json.loads((base / cfg["dataset"]["root"] / "reference" / "PLN-WTR-001_reference_scores.json").read_text(encoding="utf-8"))  # reference fixture
    langs = env.ds.plans[(DEMO_GROUP, ref["plan_version"])]  # loaded language versions
    plan = langs["en"]["plan"]  # assessed language
    say(f"== 1. Plan loaded: {plan['plan_id']} v{plan['version']} '{plan['title_en']}' | languages {sorted(langs)} | {len(plan['sections'])} sections, {len(plan['annexes'])} annexes | drafted_by_model {plan.get('drafted_by_model')}")
    prec = env.rows(DEMO_GROUP, ref["plan_version"], conf.get("mode", cfg["cpu"]["region_mode"]))  # features + code facts (inference only)
    res = score_from_criteria(rub, {c["id"]: Fraction(c["score"]) for c in ref["criteria"]}, [], prec["facts"]["facility_flags"])  # arithmetic only
    refout = {"what": "reference arithmetic: the starter pack's reference criterion scores through the scoring code (a fixture, not a model output)", "total": float(res["total"]), "domain_scores": {k: float(v) for k, v in res["domain_scores"].items()}, "verdict": res["verdict"], "facility_flags": prec["facts"]["facility_flags"], "conditions": [c["criterion"] for c in res["conditions"]]}  # record
    (out / "reference_arithmetic.json").write_text(json.dumps(refout, indent=1, ensure_ascii=False), encoding="utf-8")  # written
    say(f"== 2. Reference arithmetic (fixture marks, not the model): total {refout['total']} | domain 8 = {refout['domain_scores']['8']} | verdict {refout['verdict']}")
    card = assessment(env, prec, model, conf, _meta(man, {"plan_in_training_groups": DEMO_GROUP in man["training_groups"]}))  # the learned assessment
    crit = {c["id"]: c for c in card["criteria"]}  # by id
    c32, r32 = crit["3.2"], next(c for c in rub.criteria if c["id"] == "3.2")  # demonstrated criterion
    chk = verify_quote(c32["quote"], c32["section_ref"], prec["units"], min_words=3) if c32["quote"] else {"valid": False, "reason": "no quote"}  # re-verified here
    say("== 3. Learned assessment, criterion 3.2 (" + r32["text_en"] + ")")
    for k in "01234":  # anchors
        say(f"   anchor {k}: {r32['anchors'][k]['en']}")
    say(f"   judge score {c32['judge_assessment']['score']} -> final {c32['score']} | section {c32['section_ref']} | quote verified: {chk['valid']} ({chk['reason']})")
    say(f"   quote: \"{c32['quote']}\"")
    say(f"   reason: {c32['judge_assessment']['reason']}")
    say("== 4. Facility check (code compares numbers)")
    for fl in card["facility_flags"]:  # intake contradiction
        say(f"   section {fl['section_ref']} {fl['asset_id']}: plan claims {fl['claim']['field']} = {fl['claim']['value']}; facility record = {fl['record_value']} -> facility flag, verdict capped at Conditional")
    say("== 5. Tanker capacity against the cited inventory records")
    over = [x for x in prec["facts"]["inventory_sentences"] if x["possible_overstatement"]]  # arithmetic discrepancies
    for x in over:  # each discrepancy
        say(f"   section {x['ref']}: claims {x['claimed_by_unit']} vs cited records {x['totals_by_unit']} ({', '.join(x['records'])}) -> 5.2 capped: {card['caps_applied'].get('5.2', ['-'])[0]}")
    if not over:  # none in this plan
        say("   no claimed quantity exceeds its cited records")
    say("== 6. Domain scores, total and proposed verdict (learned marks, rubric arithmetic)")
    say("   " + " | ".join(f"D{k} {v}" for k, v in card["domain_scores"].items()))
    say(f"   total {card['total']} | weight scored 4: {card['weight_scored_4_pct']}% | automatic fails {[a['criterion'] for a in card['automatic_fails']]} | proposed verdict {card['verdict_proposed']} (a person decides)")
    say(f"   reference total {refout['total']} vs learned total {card['total']}: the learned assessment is not forced to reproduce the reference")
    say("== 7. Conditions and review flags")
    for c in card["conditions"][:6]:  # first conditions
        say(f"   condition [{c['criterion'] or 'facility'}] {c['text']} (owner {c['owner']}, due {c['due']})")
    say(f"   ... {len(card['conditions'])} conditions in total; {len(card['review_flags'])} review flags, e.g. {card['review_flags'][:4]}")
    say("== 8. Fabricated quotation")
    fab = verify_quote("the plant has two intakes", "3.2", prec["units"], min_words=3)  # the brief's example
    tampered = json.loads(json.dumps(card))  # copy of the record
    tampered["criteria"][[c["id"] for c in tampered["criteria"]].index("3.2")]["judge_assessment"]["quote"] = "the plant has two intakes"  # injected into the judge's answer
    rej = verify_record_quotes(tampered, prec["units"])  # re-verification
    say(f"   'the plant has two intakes' cited to section 3.2 -> valid {fab['valid']} ({fab['reason']}); injected into a copy of the record -> {len(rej)} rejected quote(s): {[(b['criterion'], b['where'], b['reason']) for b in rej]}; genuine record -> {len(verify_record_quotes(card, prec['units']))} rejected")
    st = validate_record(card, env.ds.schemas["scorecard"])  # three statuses
    card["record_checks"] = st  # kept with the record
    p_rec = out / f"{DEMO_GROUP}.scorecard.json"  # record
    p_rec.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")  # written
    say("== 9. Review on a clearly labelled DEMO copy (not a real review, not an approval)")
    target = next((c for c in ("3.3", "8.3", "9.3") if crit[c]["score"] is not None), "3.3")  # a criterion to override
    new = 2 if crit[target]["score"] != 2 else 1  # a different mark
    reason = {"3.3": "DEMO: Level 1 names the duty manager, but Levels 2 and 3 name no declaring position (worked example, criterion 3.3)", "8.3": "DEMO: illustrative override of the facility-plan reference", "9.3": "DEMO: illustrative override of the records criterion"}[target]  # reason shown with the override
    cond = next((c["criterion"] for c in card["conditions"] if c.get("criterion")), None)  # a condition to assign
    rv = apply_review(card, rub, DEMO_REVIEWER, overrides=[(target, new, reason)], verdict_final=None, at="demo", conditions=[(cond, "DEMO owner position", "2027-01-31")] if cond else [])  # override first
    rv = apply_review(rv, rub, DEMO_REVIEWER, verdict_final=rv["verdict_proposed"], at="demo", signoff=True)  # then a DEMO sign-off on the recomputed proposal
    rv["demo_fixture"] = True  # labelled
    rv["record_checks"] = validate_record(rv, env.ds.schemas["scorecard"])  # statuses of the reviewed copy
    p_rv = out / f"{DEMO_GROUP}.scorecard.DEMO-reviewed.json"  # reviewed copy (labelled DEMO, not a real review)
    p_rv.write_text(json.dumps(rv, ensure_ascii=False, indent=2), encoding="utf-8")  # written
    with open(out / "review_log.jsonl", "w", encoding="utf-8") as f:  # demo audit log (rewritten per run; never the project log)
        for o in rv["review"]["overrides"]:  # every logged action, with its reason
            f.write(json.dumps({"reviewer": DEMO_REVIEWER, **o, "input_sha256": record_sha(card)}, ensure_ascii=False) + "\n")  # one line
    say(f"   override {target}: {crit[target]['score']} -> {new} | reason: {reason}")
    say(f"   proposal before {card['verdict_proposed']} {card['total']} -> after DEMO review {rv['verdict_proposed']} {rv['total']} | status {rv['review_status']} | reviewer '{rv['review']['reviewer']}'")
    say("== 10. Export")
    p_rep, p_rvrep = out / f"{DEMO_GROUP}.report.html", out / f"{DEMO_GROUP}.DEMO-reviewed.report.html"  # reports
    p_rep.write_text(render_report(card, rub), encoding="utf-8")  # bilingual report of the learned assessment
    p_rvrep.write_text(render_report(rv, rub), encoding="utf-8")  # bilingual report of the DEMO copy
    rel = lambda p: p.relative_to(ROOT) if p.resolve().is_relative_to(ROOT) else p  # show paths inside the project relative to it
    say(f"   record   {rel(p_rec)}")
    say(f"   report   {rel(p_rep)}")
    say(f"   DEMO copy {rel(p_rv)} (+ report, review_log.jsonl)")
    say(f"   record checks: experimental schema (cpu_single_judge_scorecard/1.0) valid {st['experimental_schema']['valid']} | official schema valid {st['official_schema']['valid']} (judges has {len(card['judges'])} entry; the unchanged official schema requires at least 2; {len(st['official_schema']['errors'])} error(s)) | competition eligible {st['competition']['eligible']}")
    files = [p_rec, p_rep, p_rv, p_rvrep, out / "reference_arithmetic.json", out / "review_log.jsonl"]  # outputs
    prov = {"engine": CPU_ENGINE_VERSION, "configuration": sel, "family": FAMILY[conf["model"]], "artifact_used": {"name": demo_artifact_name(sel), "sha256": man["artifact_sha256"], "training_groups": man["training_groups"], "excluded_groups": man.get("excluded_groups")}, "production_artifact": {"name": sel, "sha256": prod["artifact_sha256"] if prod else None, "training_groups": prod["training_groups"] if prod else None}, "code_sha256": code_hash(), "rubric_sha256": rub.sha256, "plan_sha256": {l: v["sha256"] for l, v in langs.items()}, "outputs_sha256": {p.name: sha256_file(p) for p in files}, "independent_validation": "none: the water plan informed development", "competition": ONE_FAMILY_STATEMENT}  # provenance of this run
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")  # written
    say(f"   provenance {rel(out / 'provenance.json')}")
    (out / "demo_transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")  # transcript (every number above came from this run)
    return 0  # ok


def cmd_validate_output(args, cfg, base):
    """Report, separately, experimental-record validity, official-schema validity
    and competition eligibility for each record, and re-verify every quote
    against the plan text it cites.  Exit 1 if a record is not a valid
    experimental record or carries a quote that does not verify (official
    invalidity and ineligibility are reported, as expected for a one-judge
    record, and do not change the exit code)."""
    from .records import validate_record, verify_record_quotes  # record checks

    env = _env(cfg, base, labels=False)  # data (no gold)
    bad = 0  # failing records
    for f in args.records:  # each record
        rec = json.loads(Path(f).read_text(encoding="utf-8"))  # record
        st = validate_record(rec, env.ds.schemas["scorecard"])  # three statuses
        key = (rec["plan_id"], rec["plan_version"])  # plan identity
        qs = verify_record_quotes(rec, env.rows(*key, "heading")["units"]) if key in env.ds.plans else None  # quotes against the plan text (None = plan not loaded)
        ok = st["experimental_schema"]["valid"] and qs == []  # what a valid experimental record needs
        bad += not ok  # count
        print(json.dumps({"record": f, "experimental_schema_valid": st["experimental_schema"]["valid"], "experimental_errors": st["experimental_schema"]["errors"], "official_schema_valid": st["official_schema"]["valid"], "official_errors": st["official_schema"]["errors"], "competition_eligible": st["competition"]["eligible"], "competition_blockers": st["competition"]["blockers"], "rejected_quotes": qs}, indent=1, ensure_ascii=False))  # report
    return 1 if bad else 0  # exit code


def add_parsers(sub):
    """Register the CPU commands on the main parser."""
    p = sub.add_parser("cpu-cv")  # grouped development validation
    p.add_argument("--configs", type=lambda s: s.split(","))  # subset of configurations
    p.add_argument("--tag", default="")  # experiment tag
    p.add_argument("--robustness", action="store_true")  # also run the controlled-edit suite per configuration
    p.add_argument("--nested", action="store_true")  # nested grouped evaluation of the selection procedure
    p.add_argument("--resume", action="store_true")  # reuse saved per-configuration results made by the same code (interrupted runs)
    p = sub.add_parser("cpu-train")  # fit + save
    p.add_argument("--exclude-group")  # cpu-1.1: prepared held-out artifact without this development group
    p.add_argument("--model")  # configuration name (default [cpu].selected)
    p = sub.add_parser("cpu-score")  # assess one plan
    p.add_argument("plan")  # plan ID
    p.add_argument("--version")  # version
    p.add_argument("--model")  # artifact (configuration) name
    p.add_argument("--holdout-group")  # refit without this development group
    p.add_argument("--out")  # output folder
    p.add_argument("--competition", action="store_true")  # official invocation: refuses while eligibility evidence is unconfirmed (config/competition_eligibility.json)
    p = sub.add_parser("cpu-robustness")  # defects + mutations
    p.add_argument("--model")  # artifact (configuration) name
    p = sub.add_parser("cpu-freeze")  # freeze
    p.add_argument("--out", default=str(ROOT / "experiments" / "cpu_frozen.json"))  # manifest path
    p.add_argument("--model")  # artifact (configuration) name
    p.add_argument("--selected-from", default="")  # which development experiment justified the choice
    p = sub.add_parser("demo")  # one-command offline experimental demonstration
    p.add_argument("--out")  # output folder (default results/water_plan_demo)
    p = sub.add_parser("validate-output")  # three separate statuses of a record
    p.add_argument("records", nargs="+")  # record files
    p = sub.add_parser("review")  # human review step
    p.add_argument("record")  # scorecard or CPU assessment JSON
    p.add_argument("--reviewer", required=True)  # named person
    p.add_argument("--override", action="append")  # 'CID=SCORE::reason' (repeatable)
    p.add_argument("--dismiss-fail", action="append")  # 'CID::reason' (repeatable)
    p.add_argument("--final-verdict", choices=["Pass", "Conditional", "Refused"])  # set only by the person
    p.add_argument("--condition", action="append")  # 'CID=OWNER@YYYY-MM-DD' condition owner/due date (repeatable)
    p.add_argument("--signoff", action="store_true")  # explicit named sign-off (needs --final-verdict)
    p.add_argument("--audit-log")  # audit log path (default runs/review/review_log.jsonl)
    p.add_argument("--out")  # output path (default *.reviewed.json)
    p = sub.add_parser("report")  # bilingual reviewer view
    p.add_argument("record")  # scorecard or CPU assessment JSON
    p.add_argument("--out")  # output path (default *.html)
    p = sub.add_parser("cpu-final-eval")  # locked half, once
    p.add_argument("--frozen-manifest", required=True)  # frozen manifest
    p = sub.add_parser("cpu-posthoc-eval")  # later engine on the consumed holdout, once, labelled post-hoc
    p.add_argument("--frozen-manifest", required=True)  # frozen manifest of that engine


COMMANDS = {"demo": cmd_demo, "validate-output": cmd_validate_output, "cpu-posthoc-eval": cmd_cpu_posthoc_eval, "review": cmd_review, "report": cmd_report, "cpu-cv": cmd_cpu_cv, "cpu-train": cmd_cpu_train, "cpu-score": cmd_cpu_score, "cpu-robustness": cmd_cpu_robustness, "cpu-freeze": cmd_cpu_freeze, "cpu-final-eval": cmd_cpu_final_eval}  # dispatch table
