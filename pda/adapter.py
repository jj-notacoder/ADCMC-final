"""The single data-adapter boundary: every input record enters through here.

Input
    A dataset configuration (paths relative to a root directory): rubric,
    schemas, plan file globs, plan-link files, inventory, facilities,
    sub-assets and score records.
Output
    A `Dataset` with schema-validated records, indexes by ID, plan files
    grouped by (plan_id, version) and language, file hashes, and a list of
    quarantined records with precise errors.
Assumptions
    Field names follow the pack schemas exactly; extra fields are kept; null
    means unknown and is never turned into zero.  A second plan set in the
    same formats loads by pointing the configuration at other paths.
Failure behaviour
    Schema-invalid records are quarantined (kept with their error) and never
    silently dropped or repaired.  Duplicate plan files for the same
    (plan_id, version, language) are quarantined, because choosing one
    silently could hide a conflicting version.
"""

import glob  # expand plan file patterns such as plans/*.json
import hashlib  # immutable-input hashes for provenance
import json  # all pack files are UTF-8 JSON
from dataclasses import dataclass, field  # typed container
from pathlib import Path  # portable paths

from jsonschema import Draft202012Validator  # pack schemas are draft 2020-12

from .rubric import load_rubric  # rubric has its own loader with consistency checks


def sha256_file(path) -> str:
    """'sha256:<hex>' of a file's raw bytes."""
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()  # bytes, so encoding cannot change the hash


@dataclass
class Dataset:
    """Validated records plus indexes; produced only by `load_dataset`."""

    rubric: object  # pda.rubric.Rubric
    plans: dict  # (plan_id, version) -> {language: {"plan": dict, "path": str, "sha256": str}}
    plan_links: list  # validated plan_link records (all files)
    inventory: dict  # resource_id -> inventory record
    facilities: dict  # asset_id -> facility record
    sub_assets: dict  # sub_asset_id -> sub_asset record
    scores: dict  # asset_id -> list of score records (history), oldest first
    quarantine: list = field(default_factory=list)  # [{"source", "index", "errors"}]
    hashes: dict = field(default_factory=dict)  # file path -> sha256
    schemas: dict = field(default_factory=dict)  # schema name -> validator (reused for outputs)

    def plan_versions(self, plan_id: str) -> list:
        """All loaded versions of a plan ID, sorted."""
        return sorted(v for (p, v) in self.plans if p == plan_id)  # e.g. ["1.2", "1.2-D01"]

    def links_for(self, plan_id: str, version: str) -> list:
        """Plan-link records for exactly this plan ID and version."""
        return [l for l in self.plan_links if l["plan_id"] == plan_id and l["plan_version"] == version]  # exact match on both keys


SCHEMA_NAMES = ["plan", "plan_link", "inventory", "facility", "sub_asset", "score", "rubric", "scorecard"]  # every schema in the pack


def _validators(schemas_dir: Path) -> dict:
    """Compile one validator per pack schema."""
    return {n: Draft202012Validator(json.loads((schemas_dir / f"{n}.schema.json").read_text(encoding="utf-8"))) for n in SCHEMA_NAMES}  # name -> validator


def _errors(validator, record) -> list:
    """Human-readable schema errors for one record (empty list when valid)."""
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in sorted(validator.iter_errors(record), key=lambda e: list(map(str, e.path)))]  # path: message


def _index(records: list, key: str, source: str, quarantine: list) -> dict:
    """Index validated records by their ID; an ID that occurs more than once is
    removed entirely and quarantined (cpu-0.9 input hardening).  Silently keeping
    the last record would let one conflicting record overwrite another; as with
    duplicate plan identities, the conflict needs a human."""
    out, dup = {}, set()  # index and conflicting IDs
    for r in records:  # validated records in file order
        k = r[key]  # identity
        if k in out or k in dup:  # second (or later) record with this ID
            dup.add(k)  # remember the conflict
            out.pop(k, None)  # drop the earlier record too: neither is trusted
            quarantine.append({"source": source, "index": None, "errors": [f"duplicate {key} {k}: conflicting records removed; a human must resolve"]})  # visible in the audit
            continue  # next record
        out[k] = r  # first occurrence
    return out  # index without conflicts


def _load_records(path: Path, validator, source_name: str, quarantine: list) -> list:
    """Load a JSON array of records, keep the valid ones, quarantine the rest."""
    data = json.loads(path.read_text(encoding="utf-8"))  # parse the file
    if not isinstance(data, list):  # every record file in the pack is an array
        quarantine.append({"source": source_name, "index": None, "errors": ["file is not a JSON array"]})  # whole file rejected
        return []  # nothing usable
    good = []  # valid records
    for i, rec in enumerate(data):  # check each record separately
        errs = _errors(validator, rec)  # schema check
        if errs:  # invalid: keep the error, do not repair
            quarantine.append({"source": source_name, "index": i, "errors": errs})  # precise report
        else:  # valid
            good.append(rec)  # keep unchanged (extra fields included)
    return good  # validated records


def load_dataset(cfg: dict, root: str) -> Dataset:
    """Load and validate everything named in `cfg` (the [dataset] table).

    `root` is the directory the configured relative paths are resolved from.
    """
    base = Path(root)  # resolution base for relative paths
    schemas = _validators(base / cfg["schemas_dir"])  # compile schemas once
    quarantine, hashes = [], {}  # error list and provenance hashes
    rubric = load_rubric(str(base / cfg["rubric"]), str(base / cfg["schemas_dir"] / "rubric.schema.json"))  # validated rubric
    hashes[cfg["rubric"]] = rubric.sha256  # record rubric hash

    def recs(key: str, schema: str) -> list:
        """Load one configured record file (string path) through validation."""
        p = base / cfg[key]  # configured path
        hashes[cfg[key]] = sha256_file(p)  # provenance
        return _load_records(p, schemas[schema], cfg[key], quarantine)  # validated list

    inventory = _index(recs("inventory", "inventory"), "resource_id", cfg["inventory"], quarantine)  # index by resource ID (duplicates quarantined, never overwritten)
    facilities = _index(recs("facilities", "facility"), "asset_id", cfg["facilities"], quarantine)  # index by asset ID
    sub_assets = _index(recs("sub_assets", "sub_asset"), "sub_asset_id", cfg["sub_assets"], quarantine)  # index by sub-asset ID
    scores = {}  # asset ID -> history list
    for r in sorted(recs("scores", "score"), key=lambda r: r["computed_at"]):  # oldest first (ISO strings with the same offset sort correctly)
        scores.setdefault(r["asset_id"], []).append(r)  # append to that asset's history
    links = []  # all plan links from every configured file
    for rel in cfg.get("plan_links", []):  # several link files (city, defects, gold, hidden)
        p = base / rel  # resolved path
        if not p.exists():  # a missing optional file is recorded, not fatal
            quarantine.append({"source": rel, "index": None, "errors": ["plan_link file not found"]})  # visible in the audit
            continue  # keep loading the rest
        hashes[rel] = sha256_file(p)  # provenance
        links.extend(_load_records(p, schemas["plan_link"], rel, quarantine))  # validated links
    plans = {}  # (plan_id, version) -> language -> entry
    seen = {}  # (plan_id, version, language) -> path, to detect duplicates
    for pattern in cfg["plans"]:  # every configured glob
        for path in sorted(glob.glob(str(base / pattern))):  # sorted for deterministic order
            rel = str(Path(path).relative_to(base)).replace("\\", "/")  # stable relative name
            try:  # a broken JSON file must not stop the whole load
                plan = json.loads(Path(path).read_text(encoding="utf-8"))  # parse plan
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # unreadable file
                quarantine.append({"source": rel, "index": None, "errors": [f"unreadable: {exc}"]})  # record and continue
                continue  # next file
            errs = _errors(schemas["plan"], plan)  # schema check
            if errs:  # invalid plan: quarantine with errors
                quarantine.append({"source": rel, "index": None, "errors": errs})  # precise report
                continue  # next file
            key = (plan["plan_id"], plan["version"], plan["language"])  # identity of one language version
            if key in seen:  # two files claim the same identity: never pick one silently
                quarantine.append({"source": rel, "index": None, "errors": [f"duplicate of {seen[key]} for {key}"]})  # report the clash
                plans.get(key[:2], {}).pop(key[2], None)  # remove the earlier one too: the conflict needs a human
                continue  # next file
            seen[key] = rel  # remember the first file for this identity
            hashes[rel] = sha256_file(path)  # provenance
            plans.setdefault(key[:2], {})[key[2]] = {"plan": plan, "path": rel, "sha256": hashes[rel]}  # group languages together
    return Dataset(rubric, plans, links, inventory, facilities, sub_assets, scores, quarantine, hashes, schemas)  # validated dataset


def plan_units(plan: dict) -> list:
    """Sections then annexes as uniform 'units' with stable refs and document order.

    Each unit: {"ref", "kind" ('section'|'annex'), "heading", "text", "order"}.
    Original text is kept unchanged; normalisation happens elsewhere.
    """
    units = [{"ref": s["section_ref"], "kind": "section", "heading": s["heading"], "text": s["text"]} for s in plan["sections"]]  # sections first, file order
    units += [{"ref": a["annex_ref"], "kind": "annex", "heading": a["heading"], "text": a["text"]} for a in plan["annexes"]]  # then annexes
    for i, u in enumerate(units):  # number units in document order
        u["order"] = i  # used to keep chronology when presenting evidence
    return units  # list of dicts
