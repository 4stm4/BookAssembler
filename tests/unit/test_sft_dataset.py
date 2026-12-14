"""Source provenance, independent answers, splits and durable SFT checkpoints."""

import asyncio
import hashlib
import json
from zipfile import ZipFile

import pymupdf
import pytest

from src.ai_layer.chunker import SemanticChunker
from src.eval import sft_runs
from src.eval.sft_export import publish
from src.eval.sft_generation import candidate_prompt, formal_example, read_candidates, validate
from src.eval.sft_material import prepare_material
from src.eval.sft_models import DatasetConfig, ReviewRequest, SourceRef
from src.eval.sft_profile import CasePlan, Fact, compute_verdict, plan_cases
from src.eval.sft_runs import RunConflict, RunStore, build_run, review_example, run_dataset, save_unit
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import ContainerUnit, KnowledgeDocument, NormalizedRect, ParagraphBlock, StyledTextSpan, TextLineInline, VisualLayout


@pytest.fixture
def setup(tmp_path):
    strings = [
        "The truth value of a sentence depends on the situation about which it makes a claim.",
        "A proposition and its negation have opposite truth values in the same situation.",
    ]
    path = tmp_path / "short.pdf"
    with pymupdf.open() as pdf:
        for text in strings:
            pdf.new_page().insert_text((35, 70), text)
        pdf.set_page_labels([{"startpage": 0, "prefix": "x", "style": "D", "firstpagenum": 5}])
        pdf.save(path)
    box = NormalizedRect(.05, .07, .96, .1)
    blocks = [ParagraphBlock(
        id=f"krm-{i}", inlines=[TextLineInline(spans=[StyledTextSpan(text=text)])],
        visual_layout=VisualLayout(bounding_box=box, page_or_screen_index=i),
    ) for i, text in enumerate(strings)]
    doc = KnowledgeDocument(title="Logical evidence", root_containers=[ContainerUnit(id="section", children=blocks)])
    config = DatasetConfig(sources=[{"document_id": "book", "first_page": 1, "last_page": 2}],
                           objective="Distinguish falsehood and lack of evidence", model="local-fixture",
                           task_types=["apply_rule", "insufficient_information"], profile="negation-evidence-v1")
    with pymupdf.open(path) as pdf:
        source, materials = prepare_material(doc, SemanticChunker().build_chunks(doc, ReadingGraph(), KnowledgeGraph()),
                                             config.sources[0], pdf)
    state = build_run(config, [source], materials, "test-code")
    store = RunStore(tmp_path / "runs")
    store.create(state)
    with store.edit(state["id"]) as saved:
        saved["status"], saved["attempt"] = "queued", 1
    return store, state, config, materials, path


class Context:
    def __init__(self, cancel_after=None):
        self.progress = []
        self.cancel_after = cancel_after

    async def is_cancelled(self):
        return self.cancel_after is not None and len(self.progress) >= self.cancel_after

    async def set_progress(self, progress, *, message):
        self.progress.append((progress, message))


def _reply():
    return {"text": json.dumps({
        "concept": ("Truth conditions specify when a claim is true. An observation about one object or situation "
                    "does not establish the corresponding claim about another. Explicit contrary evidence "
                    "refutes the claim, while an incomplete description leaves its truth undetermined."),
        "applicability": "A claim about a specified situation",
        "common_errors": ["Conflating absence with refutation"],
        "tasks": [{"task_type": "apply_rule", "input": "What follows if a warehouse report omits inventory?",
                   "target": "The omission leaves the inventory unknown.",
                   "evidence": "truth value of a sentence depends on the situation", "terms": {}}],
    }), "usage": {"eval_count": 20}, "truncated": False}


def test_distinguishes_false_unknown_and_other_subject():
    facts = [Fact("A", "open", False), Fact("B", "locked", True)]
    assert compute_verdict(facts, Fact("A", "open", True)) == "refuted"
    assert compute_verdict(facts, Fact("A", "open", False)) == "confirmed"
    assert compute_verdict(facts, Fact("B", "open", False)) == "unknown"
    assert compute_verdict(facts, Fact("B", "open", True)) == "unknown"
    with pytest.raises(ValueError, match="Conflicting"):
        compute_verdict(facts+[Fact("A", "open", True)], Fact("B", "locked", True))


def test_plan_freezes_independent_families_before_generation():
    sizes = {"train": 30, "valid": 10, "test": 20}
    types = ["apply_rule", "insufficient_information"]
    plan = plan_cases(sizes, 42, types)
    assert plan == plan_cases(sizes, 42, types)
    assert len({case.group_id for case in plan}) == len(plan) == 60
    assert len({(case.family, case.split) for case in plan}) == 3
    assert {case.goal for case in plan if case.split == "test"} == {"confirmed", "refuted", "unknown"}


def test_cancel_resume_and_idempotent_export_keep_coordinates(setup, monkeypatch):
    store, state, config, materials, path = setup
    key = state["id"]
    assert store.create(build_run(config, state["sources"], materials, "test-code"))[1] is False
    assert asyncio.run(run_dataset(store, key, 1, Context(cancel_after=4)))["status"] == "cancelled"
    completed = store.load(key)["examples"]
    assert len(completed) == 3
    reopened = RunStore(store.root)
    with reopened.edit(key) as value:
        value["status"], value["attempt"] = "queued", 2
    monkeypatch.setattr(sft_runs, "generate_configured_text", lambda *args: _reply())
    asyncio.run(run_dataset(reopened, key, 2, Context()))
    finished = reopened.load(key)
    assert finished["examples"][:3] == completed
    assert len(finished["examples"]) == 61
    assert sum(e["review_status"] == "candidate" for e in finished["examples"]) == 1
    export = publish(reopened, key)
    assert publish(reopened, key) == export
    assert export["quality"]["program_verified"] == 60
    assert export["quality"]["human_accepted"] == 0
    directory = reopened.path(key).parent / export["id"]
    with ZipFile(directory / "evaluator.zip") as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["sizes"] == {"train": 30, "valid": 10, "test": 20}
        assert all(hashlib.sha256(bundle.read(file)).hexdigest() == sha for file, sha in manifest["files"].items())
        raw = [json.loads(line) for line in bundle.read("examples.jsonl").splitlines()]
        assert raw[0]["source_refs"][0]["bbox"] == [.05, .07, .96, .1]
        assert raw[0]["source_refs"][0]["printed_page"] == "x5"
        assert raw[0]["source_refs"][0]["pdf_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        lookup = {e["example_id"]: e for e in raw}
        for side in map(json.loads, bundle.read("sidecar.jsonl").splitlines()):
            row = bundle.read(side["file"]).splitlines()[side["line"]-1]
            assert side["sha256"] == hashlib.sha256(row).hexdigest()
            assert lookup[side["example_id"]]["review_status"] == "accepted"
            messages = json.loads(row)["messages"]
            assert [m["role"] for m in messages] == ["user", "assistant"]
            assert set(messages[0]) == {"role", "content"}
    with ZipFile(directory / "train-only.zip") as bundle:
        assert set(bundle.namelist()) == {"train.jsonl", "manifest.json", "sidecar.jsonl", "README.md"}


def test_rejects_duplicate_copy_leak_and_unreviewed_publication(setup):
    store, state, config, materials, _ = setup
    key, material = state["id"], materials[0]
    [candidate] = read_candidates(key, config, material, "free", _reply(), candidate_prompt(config, material))
    assert candidate.review_status == "candidate"
    assert save_unit(store, key, 1, "one", [candidate])
    duplicate = candidate.model_copy(deep=True, update={"example_id": "other"})
    assert save_unit(store, key, 1, "two", [duplicate])
    assert save_unit(store, key, 1, "two", [duplicate])
    saved = store.load(key)
    assert len(saved["examples"]) == 2
    assert saved["examples"][-1]["review_status"] == "rejected"
    assert "exact_input" in saved["examples"][-1]["rejection_reasons"][0]
    with store.edit(key) as state:
        state["status"] = "completed"
    with pytest.raises(RunConflict, match="No examples"):
        publish(store, key)
    with pytest.raises(RunConflict, match="manual assessments"):
        review_example(store.load(key), candidate.example_id, ReviewRequest(
            reviewer="tester", basis="Looked at the source", decision="accepted"))
    copy = candidate.model_copy(update={"target": material.text})
    assert any(c.name == "copying" and c.status == "failed" for c in validate(copy, material.text, [], "en"))
    leak = candidate.model_copy(update={"input": candidate.input+"\nCorrect answer: "+candidate.target})
    assert any(c.name == "leakage" and c.status == "failed" for c in validate(leak, material.text, [], "en"))
    result = review_example(store.load(key), candidate.example_id, ReviewRequest(
        reviewer="tester", basis="Checked the source and solved the task", decision="accepted",
        verified_extraction=True, verified_source=True, verified_answer=True))
    assert result["review"]["kind"] == "human"


def test_changed_formal_answer_fails_verifier(setup):
    _, state, config, _, _ = setup
    params = {k: v for k, v in state["split_plan"]["formal"][0].items() if k not in {"facts", "query"}}
    example = formal_example(state["id"], config, CasePlan(**params),
                             [SourceRef.model_validate(ref) for ref in state["formal_evidence"]])
    wrong = example.model_copy(update={"target": "refuted" if example.target != "refuted" else "confirmed"})
    assert any(c.name == "answer_correctness" and c.status == "failed" for c in validate(wrong, "", [], "ru"))


def test_semantic_train_preserves_typed_inputs_and_closed_split(setup, monkeypatch):
    from src.eval.learning_contract import FactClaimInput, adapt_formal
    from src.eval.sft_export import publish_semantic
    from src.eval.sft_models import Example

    store, state, _, _, _ = setup
    key = state["id"]
    monkeypatch.setattr(sft_runs, "generate_configured_text", lambda *args: _reply())
    asyncio.run(run_dataset(store, key, 1, Context()))
    first = publish_semantic(store, key)
    assert publish_semantic(RunStore(store.root), key) == first
    path = store.path(key).parent / first["dataset_version"] / "semantic-train.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == first["sha256"]
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == {"audit.jsonl", "contract.json", "manifest.json", "messages.jsonl",
                                          "sidecar.jsonl", "train.jsonl"}
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["sizes"] == {"train": 30}
        assert manifest["files"] == {name: hashlib.sha256(archive.read(name)).hexdigest()
                                     for name in archive.namelist() if name != "manifest.json"}
        rows = [json.loads(line) for line in archive.read("train.jsonl").splitlines()]
        audit = [json.loads(line) for line in archive.read("audit.jsonl").splitlines()]
        for row, metadata in zip(rows, audit, strict=True):
            assert row["split"] == "train"
            assert set(row["input"]) == {"facts", "claim"}
            assert type(row["input"]["claim"]["positive"]) is bool
            assert row["example_id"] == metadata["example_id"]
            assert metadata["sources"][0]["bbox"] == [.05, .07, .96, .1]
        assert any(not row["input"]["claim"]["positive"] for row in rows)
        assert all(row["target"] == {"label": "unknown"} or row["target"]["label"] in ("confirmed", "refuted")
                   for row in rows)
        all_bytes = b"".join(archive.read(name) for name in archive.namelist())
        for raw in store.load(key)["examples"]:
            if raw["split"] != "train" or raw["review_status"] != "accepted":
                assert raw["example_id"].encode() not in all_bytes
    with pytest.raises(ValueError):
        FactClaimInput.model_validate({"facts": [], "claim": {"subject": "a", "predicate": "заряжен", "positive": 0}})
    legacy = next(Example.model_validate(e) for e in store.load(key)["examples"] if e["example_id"] == rows[0]["example_id"])
    legacy.semantic_input = None
    assert adapt_formal(legacy, "ru").model_dump(mode="json") == rows[0]["input"]
    legacy.verification["facts"][0]["positive"] = "false"
    with pytest.raises(ValueError):
        adapt_formal(legacy, "ru")


def test_request_binding_is_durable_and_rejects_changed_intent(setup):
    store, state, _, _, _ = setup
    key = state["id"]
    assert store.bind_request("mcp-fixture", "intent", key) == key
    reopened = RunStore(store.root)
    assert reopened.find_request("mcp-fixture", "intent") == key
    with pytest.raises(RunConflict, match="request ID"):
        reopened.find_request("mcp-fixture", "changed-intent")


def test_pause_preserves_returned_provider_batch(setup, monkeypatch):
    store, state, _, _, _ = setup
    key = state["id"]
    calls = []

    def generate(*args):
        calls.append(args)
        if len(calls) == 1:
            with store.edit(key) as saved:
                assert saved["inflight"].startswith("book:")
                saved["status"] = "pausing"
        return _reply()

    monkeypatch.setattr(sft_runs, "generate_configured_text", generate)
    assert asyncio.run(run_dataset(store, key, 1, Context()))["status"] == "cancelled"
    checkpoint = store.load(key)
    assert len(checkpoint["generation_batches"]) == 1
    assert "inflight" not in checkpoint
    with store.edit(key) as saved:
        saved["status"], saved["attempt"] = "queued", 2
    assert asyncio.run(run_dataset(store, key, 2, Context()))["status"] == "completed"
    final = store.load(key)
    assert len(calls) == len(final["generation_batches"]) == len(final["split_plan"]["free"])
    assert set(checkpoint["completed"]).issubset(final["completed"])


def test_small_plan_checks_label_shortcuts_before_using_the_provider():
    from src.eval.sft_profile import case_facts, plan_without_shortcuts, render_case, shortcut_markers

    sizes = {"train": 6, "valid": 0, "test": 0}
    types = ["apply_rule", "insufficient_information"]
    original = [(item.split, render_case(item.family, *case_facts(item), "ru"), item.goal)
                for item in plan_cases(sizes, 42, types)]
    assert shortcut_markers(original)
    seed, plan = plan_without_shortcuts(sizes, 42, types, "ru")
    assert seed != 42 and (seed, plan) == plan_without_shortcuts(sizes, 42, types, "ru")
    assert len(plan) == sizes["train"]
    assert {c.goal for c, _, _ in plan} == {"confirmed", "refuted", "unknown"}
    assert not shortcut_markers([(c.split, render_case(c.family, facts, claim, "ru"), c.goal)
                                 for c, facts, claim in plan])
