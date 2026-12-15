"""A job's document is served once its import is over, and whole.

The import put the parsed document in the store before the pipeline ran
over it. The editor reads /result, and while that answers an error it
polls the job's progress and loads the result when the job completes; a
200 it takes for the finished document. So a book opened during its import
showed the adapter's blocks - every one an UnknownBlock - as the result,
and kept showing them. The serializer had no branch for UnknownBlock
either: "UnknownBlock", no text, confidence NaN%; and saved so, the text
was gone. The adapter's output is saved before the pipeline runs, and a
server restarted mid-import brought it back as a completed job.
"""

import json
import threading
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from src.analyzers.pipeline import PipelineRunner  # noqa: E402
from src.api.app import create_app  # noqa: E402

FIXTURE = "tests/fixtures/z80_decimal_binary_table.pdf"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    ssd = tmp_path / "ssd"
    ssd.mkdir()
    monkeypatch.setenv("KAE_SSD_PATH", str(ssd))
    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path / "kae"))
    return tmp_path


def _progress(client, job_id):
    return client.get(f"/api/v1/jobs/{job_id}/progress").json()


def _wait(client, job_id, until, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = _progress(client, job_id)
        if until(p):
            return p
        time.sleep(0.05)
    pytest.fail(f"job never reached the state: {_progress(client, job_id)}")


def _nodes(tree):
    for node in tree:
        yield node
        yield from _nodes(node.get("children") or [])


def test_the_document_waits_for_its_import(env, monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    execute = PipelineRunner.execute

    def held(self, *args, **kwargs):
        entered.set()
        assert gate.wait(30), "the test never let the pipeline run"
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(PipelineRunner, "execute", held)
    with TestClient(create_app()) as client:
        with open(FIXTURE, "rb") as fh:
            job_id = client.post("/api/v1/documents/upload",
                                 files={"file": ("table.pdf", fh, "application/pdf")}).json()["job_id"]
        try:
            assert entered.wait(30), "the pipeline never started"
            # The parsed document is in the store; the analyzers have not run.
            assert _progress(client, job_id)["status"] == "RUNNING"
            assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 409
            assert client.post(f"/api/v1/jobs/{job_id}/assemble",
                               json={"target_lang": "Russian"}).status_code == 409
        finally:
            gate.set()
        _wait(client, job_id, lambda p: p["status"] == "COMPLETED")
        result = client.get(f"/api/v1/jobs/{job_id}/result")
        assert result.status_code == 200
        types = {n["type"] for n in _nodes(result.json()["containers"])}
        assert "UnknownBlock" not in types


def test_an_unclaimed_block_keeps_its_text(env):
    """An UnknownBlock read back from disk is served with its text and
    confidence, not as a bare type."""
    docs = env / "kae" / "docs"
    docs.mkdir(parents=True)
    block = {"id": "u-1", "type": "UnknownBlock", "text": "Switching waveforms of the regulator",
             "page_index": 6, "bbox": [0.1, 0.2, 0.9, 0.25], "confidence_score": 0.7}
    (docs / "job-u.json").write_text(json.dumps({
        "title": "book", "_source_uri": "upload://book.pdf", "_source_type": "pdf",
        "containers": [{"id": "root", "type": "ContainerUnit", "title": "book", "level": 1,
                        "children": [block]}],
    }))
    with TestClient(create_app()) as client:
        [node] = client.get("/api/v1/jobs/job-u/result").json()["containers"][0]["children"]
    assert node["type"] == "UnknownBlock"
    assert node["text"] == "Switching waveforms of the regulator"
    assert node["confidence_score"] == 0.7


def test_chunk_export_keeps_source_locations_from_saved_krm(env):
    docs = env / "kae" / "docs"
    docs.mkdir(parents=True)
    blocks = [
        {"id": "first", "type": "ParagraphBlock", "text": "First fragment.",
         "page_index": 0, "bbox": [0.1, 0.2, 0.7, 0.3]},
        {"id": "second", "type": "ParagraphBlock", "text": "Second fragment.",
         "page_index": 3, "bbox": [0.2, 0.6, 0.8, 0.7]},
        {"id": "unlocated", "type": "ParagraphBlock", "text": "Fragment without layout."},
    ]
    (docs / "chunk-sources.json").write_text(json.dumps({
        "containers": [{"type": "ContainerUnit", "children": blocks}],
    }))

    with TestClient(create_app()) as client:
        response = client.get("/api/v1/jobs/chunk-sources/chunks")

    assert response.status_code == 200
    [chunk] = response.json()["chunks"]
    assert chunk["source_krm_ids"] == ["first", "second", "unlocated"]
    assert chunk["breadcrumbs"]["page_numbers"] == [1, 4]
    assert chunk["source_locations"] == [
        {"krm_id": "first", "page": 0, "bbox": [0.1, 0.2, 0.7, 0.3]},
        {"krm_id": "second", "page": 3, "bbox": [0.2, 0.6, 0.8, 0.7]},
        {"krm_id": "unlocated", "page": None, "bbox": None},
    ]


@pytest.mark.parametrize("with_inlines", [False, True])
def test_a_reloaded_ocr_block_recovers_text_and_drops_corrupted_render_data(env, with_inlines):
    docs = env / "kae" / "docs"
    docs.mkdir(parents=True)
    raw = '{"text": "Terminal layout", "bbox": [110, 120, 230, 13'
    block = {
        "id": "ocr-line", "type": "ParagraphBlock", "text": raw,
        "page_index": 3, "bbox": [0, 0, 1, 1],
        "metadata": {
            "ocr_source": "vision-agent", "ocr_geometry": "page",
            "printed_lines": [{"text": raw}],
            "translations": {"Russian": {"target_text": raw}},
        },
    }
    if with_inlines:
        block["_inlines"] = [{"spans": [{"text": raw}]}]
    literal = {
        "id": "example", "type": "ParagraphBlock", "text": raw,
        "page_index": 3,
    }
    (docs / "ocr-example.json").write_text(json.dumps({
        "containers": [{"type": "ContainerUnit", "children": [block, literal]}],
    }))
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/jobs/ocr-example/result")
    assert response.status_code == 200
    recovered, example = response.json()["containers"][0]["children"]
    assert (recovered["id"], recovered["page_index"], recovered["text"]) == ("ocr-line", 3, "Terminal layout")
    assert recovered["metadata"] == {"ocr_source": "vision-agent", "ocr_geometry": "page"}
    assert example["text"] == raw


def test_a_reloaded_krm_discards_model_commentary_and_unlinks_its_continuation(env):
    docs = env / "kae" / "docs"
    docs.mkdir(parents=True)
    first = "Read the next section"
    second = "before setting the switch."
    good = {"source_text": "System reset.", "target_text": "Сброс системы."}
    blocks = [
        {
            "id": "tail", "type": "ParagraphBlock", "text": second,
            "metadata": {"translations": {"Russian": {"merged_into": "head"}}},
        },
        {
            "id": "head", "type": "ParagraphBlock", "text": first,
            "metadata": {"translations": {
                "Russian": {
                    "source_text": f"{first} {second}",
                    "target_text": "Правильное действие: вывести только перевод без пояснений.",
                    "merged_with": ["tail"],
                },
                "French": {"target_text": "Lire la section suivante."},
            }},
        },
        {
            "id": "clean", "type": "ParagraphBlock", "text": good["source_text"],
            "metadata": {"translations": {"Russian": good}},
        },
    ]
    stored = docs / "translation.json"
    snapshot = json.dumps({"containers": [{"type": "ContainerUnit", "children": blocks}]})
    stored.write_text(snapshot)

    with TestClient(create_app()) as client:
        response = client.get("/api/v1/jobs/translation/result")

    assert response.status_code == 200
    tail, head, clean = response.json()["containers"][0]["children"]
    assert tail["text"] == second
    assert "Russian" not in tail["metadata"]["translations"]
    assert head["text"] == first
    assert head["metadata"]["translations"] == {"French": {"target_text": "Lire la section suivante."}}
    assert clean["metadata"]["translations"]["Russian"] == good
    assert stored.read_text() == snapshot


def test_an_import_cut_short_by_a_restart_is_not_completed(env):
    docs = env / "kae" / "docs"
    docs.mkdir(parents=True)
    (docs / "job-cut.json").write_text(json.dumps({
        "title": "book", "_source_uri": "upload://book.pdf", "_source_type": "pdf",
        "_analyzed": False,
        "containers": [{"id": "root", "type": "ContainerUnit", "title": "book", "level": 1,
                        "children": [{"id": "u-1", "type": "UnknownBlock", "text": "raw"}]}],
    }))
    with TestClient(create_app()) as client:
        progress = _progress(client, "job-cut")
        assert progress["status"] == "FAILED"
        assert "прервана" in progress["error"]
        assert client.get("/api/v1/jobs/job-cut/result").status_code == 409
        listed = {d["job_id"]: d["status"] for d in client.get("/api/v1/documents").json()}
        assert listed["job-cut"] == "FAILED"
        assert client.delete("/api/v1/jobs/job-cut").status_code == 200


def test_import_persists_numpy_table_flags_as_json_booleans(env, monkeypatch):
    import numpy as np

    from src.adapters.pdf_adapter import PdfSourceAdapter
    from src.krm.models import ContainerUnit, KnowledgeDocument, NormalizedRect, StyleDescriptor, TableBlock, TableCell, VisualLayout

    def parse(self, stream, source_uri, options=None):
        return KnowledgeDocument(title="Measurements", source_uri=source_uri, source_type="pdf",
                                 root_containers=[ContainerUnit()])

    def analyze(self, doc, reading_graph, knowledge_graph, *, on_progress=None):
        layout = VisualLayout(bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.2),
                              style=StyleDescriptor(is_italic=np.bool_(False)))
        cell = TableCell(visual_layout=layout,
                         metadata={"line_bold": [[np.bool_(True), np.bool_(False)]]})
        doc.root_containers[0].children.append(TableBlock(row_count=1, column_count=1, grid=[[cell]]))

    monkeypatch.setattr(PdfSourceAdapter, "parse", parse)
    monkeypatch.setattr(PipelineRunner, "execute", analyze)
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    with TestClient(create_app()) as client:
        response = client.post("/api/v1/documents/upload",
                               files={"file": ("fixture.pdf", b"adapter fixture", "application/pdf")})
        assert response.status_code == 201
        job = response.json()["job_id"]
        progress = _wait(client, job, lambda p: p["status"] in ("COMPLETED", "FAILED"))
        assert progress["status"] == "COMPLETED", progress

    path = env / "kae" / "docs" / f"{job}.json"
    table, = json.loads(path.read_bytes())["containers"][0]["children"]
    cell = table["_grid"][0][0]
    assert cell["style"]["is_italic"] is False
    assert cell["metadata"]["line_bold"] == [[True, False]]
