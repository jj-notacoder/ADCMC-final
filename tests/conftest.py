"""Shared pytest fixtures.

The `scripted_judge` factory builds test doubles that answer from a table of
{criterion_id: (score, quote, section_ref)}.  They exercise pipeline
mechanics only; they are never used to claim model accuracy.
"""

import json  # fixtures and replies
import re  # read the criterion ID from a prompt
from datetime import datetime  # pinned evaluation time
from pathlib import Path  # paths

import pytest  # test framework

from pda.adapter import load_dataset, plan_units  # data boundary
from pda.models import CachedClient, ScriptedClient  # model interface + test double
from pda.pipeline import load_config  # configuration

ROOT = Path(__file__).resolve().parent.parent  # project root
PACK = ROOT / "Challenge_02_Starter_Pack"  # starter pack
T_EVAL = datetime.fromisoformat("2026-09-10T11:00:00+04:00")  # pinned evaluation time


@pytest.fixture(scope="session")
def cfg_base():
    """(config, base dir) of the default configuration."""
    return load_config(str(ROOT / "config" / "default.toml"))  # parsed TOML + base


@pytest.fixture(scope="session")
def ds(cfg_base):
    """Validated starter-pack dataset (loaded once per test session)."""
    cfg, base = cfg_base  # unpack
    return load_dataset(cfg["dataset"], str(base / cfg["dataset"]["root"]))  # load


@pytest.fixture(scope="session")
def rubric(ds):
    """Rubric v1.0 from the pack."""
    return ds.rubric  # already validated


@pytest.fixture(scope="session")
def reference():
    """PLN-WTR-001 reference criterion scores (a fixture, never model output)."""
    return json.loads((PACK / "reference" / "PLN-WTR-001_reference_scores.json").read_text(encoding="utf-8"))  # parse


def units_of(ds, plan_id, version, lang="en"):
    """Plan units for one language version."""
    return plan_units(ds.plans[(plan_id, version)][lang]["plan"])  # sections + annexes


def table_reply(table: dict, default=(2, None, None), found=()):
    """Reply function for ScriptedClient answering from a criterion table."""

    def reply(system: str, user: str) -> str:
        """Answer the criterion named in the prompt's last line."""
        cid = re.search(r"Return the JSON for criterion (\S+) now", user).group(1)  # requested criterion
        score, quote, ref = table.get(cid, default)  # scripted answer
        if quote is None:  # pick the first sentence of the first shown section as a valid quote
            m = re.search(r"^\[(\S+)\] .*\n(.+?\.)", user.split("Plan sections:")[1], flags=re.M)  # first section and sentence
            ref, quote = m.group(1), m.group(2)[:150].rsplit(" ", 1)[0]  # truncate on a word boundary
        return json.dumps({"criterion_id": cid, "score": score, "quote": quote, "section_ref": ref, "reason": "scripted", "context_flag": True, "auto_fail_found": cid in found})  # JSON reply

    return reply  # function


@pytest.fixture
def scripted_judge(tmp_path):
    """Factory: scripted_judge(name, family, table) -> cached ScriptedClient."""

    def make(name, family, table, default=(2, None, None), cache=None, found=()):
        """Build one cached scripted judge."""
        client = ScriptedClient({"name": name, "model": f"scripted-{name}", "family": family, "local": True}, table_reply(table, default, found))  # test double
        return CachedClient(client, str(cache or tmp_path / "cache"), {"prompt": "test"})  # with cache

    return make  # factory
