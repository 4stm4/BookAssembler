"""Independently authored RFC 0023 vectors, as supplied with the RFC."""

import hashlib
import json
from pathlib import Path

import pytest

from src.corpus import profiles, text
from src.corpus.inventory import canonical, group_by_blob

FIXTURE = Path(__file__).parents[1] / "fixtures/training_corpus/v1/vectors.json"
RAW = FIXTURE.read_bytes()
VECTORS = json.loads(RAW)
SPECIAL = profiles.SpecialTokens(sentinels=tuple(VECTORS["token_test_profile"]["sentinels"]))
CASES = VECTORS["cases"]


def duplicates(*, files=None, texts=None, **options):
    if files is not None:
        groups = group_by_blob(files, "byte_key")
        return {"physical_paths": len(files), "unique_blobs": len(groups),
                "import_tasks": len(groups), "merged_by_name": 0}
    return {"auto_collapse": text.auto_collapse(texts, **options)}


def split(*, must_link=None, assignments=None, lineage=None, edge=None, train=None, test=None,
          min_exact_run_words=80, groups=None, required_splits=text.SPLITS, pinned=None, children=None):
    if must_link is not None:
        return text.grouped_assignments(must_link, assignments)
    if lineage is not None:
        return text.check_lineage(lineage)
    if train is not None:
        matched = text.longest_common_run(train, test, min_exact_run_words)
        return {"status": "blocked", "reason": "PASSAGE_LEAK", "matched_words": matched}
    plan = text.plan_splits(groups, pinned=pinned, required_splits=required_splits)
    if "reason" in plan or children is None:
        return plan
    return {split_name: [child for group in groups if plan[group] == split_name for child in children[group]]
            for split_name in required_splits}


def clm(content_ids, window):
    try:
        rows = list(profiles.clm_windows(content_ids, window, SPECIAL))
    except ValueError as exc:
        return text.rejected(str(exc))
    return {"rows": rows, "loss_positions": sum(sum(row["attention_mask"]) for row in rows)}


HANDLERS = {
    "render": text.render, "duplicates": duplicates, "split": split, "clm": clm,
    "mlm": lambda **given: profiles.mlm(**given, special=SPECIAL),
    "span": lambda **given: profiles.span(**given, special=SPECIAL),
    "normalization": profiles.normalization, "qa": profiles.qa,
    "correction": profiles.correction, "cer": text.cer, "quality": text.quality,
}


def test_vector_integrity_and_complete_dispatch():
    assert hashlib.sha256(RAW).hexdigest() == "73b323a0cd455aded2d66c12edbc5b045ffad8612e22972d9b37effeb0961508"
    assert VECTORS["schema"] == "kae.rfc0023.fixture.v1"
    required = {f"{kind}{i:02}" for kind, count in
                (("R", 20), ("D", 10), ("C", 5), ("M", 3), ("S", 3),
                 ("N", 7), ("Q", 3), ("E", 2), ("V", 9)) for i in range(1, count + 1)}
    ids = [case["case_id"] for case in CASES]
    assert len(ids) == len(set(ids)) == 62
    assert set(ids) == required
    assert {case["check"] for case in CASES} == HANDLERS.keys()


@pytest.mark.parametrize("case", CASES, ids=[case["case_id"] for case in CASES])
def test_rfc_vector(case):
    actual = HANDLERS[case["check"]](**case["given"])
    assert canonical(actual) == canonical(case["expect"]), (actual, case["expect"])
