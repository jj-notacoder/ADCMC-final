# Configuration fields (`config/default.toml`)

JSON does not allow comments, so the field descriptions for the TOML and JSON configuration live here.

## `[dataset]` — the single data-adapter boundary
| Key | Meaning |
|---|---|
| `root` | Folder holding the data, relative to the config file. Point it at another folder to load a second plan set without code changes. |
| `rubric`, `schemas_dir` | Rubric file and the folder of JSON Schemas. |
| `plans` | Glob patterns for plan files (`*.en.json`, `*.ar.json`). Language versions are grouped by `plan_id` + `version`. |
| `plan_links` | Plan-link files; links are matched to plans by `plan_id` + `plan_version`. |
| `inventory`, `facilities`, `sub_assets`, `scores` | Record files for code checks. |

## `[run]`
| Key | Meaning |
|---|---|
| `evaluation_time` | Pinned clock for expiry/freshness checks and the scorecard's `computed_at` (byte-identical replays). |
| `primary_language` | Language assessed when both versions exist (`en`). |
| `cache_dir`, `output_dir` | Model-call cache and run outputs. |
| `criterion_terms` | Search-term file (below). |
| `facility_condition_criteria` | Criteria whose conditions follow the facility-flag conditions. |
| `near_threshold_margin` | "Within N points" for review flags (inclusive). |
| `unknown_drafting_family` | `warn` records an unmapped `drafted_by_model` label; `block` refuses to run. |

## `[retrieval]`
`mode` = `full` (every section and annex), `bm25` (top `top_k`), or `bm25_bidir` (top `top_k` plus `top_back` from the later half of the plan).

## `[judging]`
`panel_size` (3 = odd panel, integer medians when complete), `max_retries` (extra attempts after a malformed answer or rejected quote), `min_quote_words`.

## `[facts]`
Which code facts each criterion's judges see: `inventory`, `relied_on`, `outside_help`, `plan_fields`, `layout`, `bilingual`.

## `[[judges]]`
One table per model, in preference order. `provider` = `anthropic` (official SDK; credentials from `ANTHROPIC_API_KEY` or an `ant auth login` profile) or `openai_compatible` (`base_url`, optional `api_key_env`). `family` is the developer/lineage: two models of one family count once, and the family matching a plan's `drafted_by_model` (or one of `aliases`) is excluded. Optional: `effort`, `max_tokens`, `timeout_s`, `temperature` (default 0; recorded as `unsupported` for providers that reject sampling parameters), `licence`.

## `criterion_terms.json`
Per criterion, English and Arabic search terms (substrings of normalised text). Used to rank sections and for the absence test: a criterion is scored 0 without a model call only when **no** term occurs anywhere in the plan. Terms are deliberately broad (stems such as `train`, `declar`), because a missing term can only cause an extra model call, while an over-narrow list can cause a false absence. The audit found and fixed four false absences from narrow terms (EXPERIMENTS.md, E2-r).

## `[cpu]` — CPU engine (no model calls, no credentials, no network)
| Key | Meaning |
|---|---|
| `criterion_facets` | Facet spec file (below). |
| `feature_cache_dir` | Content-addressed cache of feature rows (plan hashes, links, versions, spec, terms, region mode, evaluation time, rubric hash). Safe to delete. |
| `artifact_dir` | Trained estimators: `<configuration>/model.joblib` + `manifest.json` (artifact sha256, code sha256, training groups, label hash, library versions). An artifact whose hash does not match its manifest is refused. |
| `output_dir` | Assessments of plans scored with `pda cpu-score` (`*.assessment.json`). |
| `selected` | Configuration trained by `pda cpu-train` (from `pda/cpu_experiments.py` `CONFIGS`; the submitted model, chosen by a comparison rule written down before the run). |
| `auto_fail_policy` | `apply`: an estimated mark at or below a criterion's automatic-fail maximum proposes the fail (flagged `auto_fail_not_verified_by_code`); `flag`: only code facts and CPU heuristics can fail a plan. |
| `region_mode` | `heading` (units whose heading matches the spec, else BM25 top units, plus one hop of "see Section/Annex" cross-references), `heading_noxref`, or `full` (whole plan). |

## `criterion_facets.json`
Per criterion, derived from the rubric anchor text (not from expert scores): `headings` (regex over the normalised unit heading that selects the evidence region), `core` (elements anchor 3 asks for together), `plus` (what anchor 4 adds), `neg` (anchor-1 wording), optional `key` + `weak` (an element whose total absence defines anchors 0–1: level 1 if a `weak` element is present, else 0), `partial` (elements that justify anchor 2 with no core element), `must3` (an element anchor 3 cannot do without; not asserted -> capped at 2). Engine v2 adds: `weak2` (with the key element missing, these still justify anchor 2, e.g. a qualitative trigger), `count_caps` `{facets, caps}` (with k of the listed elements present anywhere in the plan, including headings of non-empty sections, the mark is capped at `caps[k]`; 10.3: none → 0, one → 1) and `sequence: true` (7.4: sentence-opening timings must not run backwards within a phase, else ≤ 2). Facet names are the patterns in `pda/evidence.py` `FACETS` plus derived facets (`trigger_quant`, `qualitative_trigger`, `declarer_position`, `declarer_org`, `validated_ev`). The configuration's `caps` list selects the post-processing rules (`key`, `coverage`, `count`, `sequence`, `af_floor`; see `pda/cpu_model.finalize`).
