"""Rubric v1.0 structure and rubric-as-data behaviour."""

import copy  # modify a copy of the rubric
import json  # rubric file

import pytest  # test framework

from pda import scoring as S  # scoring
from pda.rubric import RubricError, rubric_from_dict  # loader

from .conftest import PACK  # starter pack path

SCHEMA = str(PACK / "schemas" / "rubric.schema.json")  # rubric schema


def test_v1_structure(rubric):
    """10 domains, 44 criteria, weights summing to 100, anchors 0-4 in both languages."""
    assert rubric.version == "1.0"  # pinned version
    assert [float(rubric.domain_weight(d["id"])) for d in rubric.domains] == [8, 10, 12, 14, 14, 12, 12, 8, 5, 5]  # v1.0 weights (validation expectation, not a scoring config)
    assert len(rubric.criteria) == 44  # criteria count
    assert [len(rubric.criteria_in(d["id"])) for d in rubric.domains] == [5, 4, 5, 5, 4, 5, 4, 4, 3, 5]  # criteria per domain
    assert rubric.total_weight == 100  # weights sum to 100
    for c in rubric.criteria:  # every criterion
        for s in "01234":  # every level
            assert c["anchors"][s]["en"].strip() and c["anchors"][s]["ar"].strip()  # both languages present
            assert any("؀" <= ch <= "ۿ" for ch in c["anchors"][s]["ar"])  # Arabic text really is Arabic


def test_changed_weight_changes_total(rubric, reference, tmp_path):
    """Editing a weight in the FILE changes the total with no code change."""
    scores = {c["id"]: c["score"] for c in reference["criteria"]}  # reference marks
    base_total = S.total_score(rubric, S.domain_scores(rubric, scores))  # 71.15
    data = copy.deepcopy(rubric.raw)  # copy of the file content
    data["domains"][7]["weight"] = 20  # domain 8 weight 8 -> 20
    rub2 = rubric_from_dict(data, SCHEMA, str(tmp_path))  # load modified rubric
    new_total = S.total_score(rub2, S.domain_scores(rub2, scores))  # recompute
    assert new_total != base_total  # scores follow the data
    assert new_total == base_total + 12 * S.domain_scores(rub2, scores)["8"] / 100  # exactly the extra weight times domain 8's score


def test_invalid_rubric_rejected(rubric, tmp_path):
    """A criterion pointing at a missing domain is refused, not repaired."""
    data = copy.deepcopy(rubric.raw)  # copy
    data["criteria"][0]["domain"] = "99"  # broken reference
    with pytest.raises(RubricError):  # must fail loudly
        rubric_from_dict(data, SCHEMA, str(tmp_path))  # load
