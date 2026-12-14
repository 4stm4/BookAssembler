import io
import json
import time

import pytest
from PIL import Image, ImageDraw

from src.assembler import technical_recognition as recognition
from src.assembler.latex_builder import build_latex
from src.krm.models import CaptionBlock, ContainerUnit, FigureBlock, KnowledgeDocument, NormalizedRect, VisualLayout


def scan():
    image = io.BytesIO()
    raster = Image.new("L", (1000, 200), "white")
    drawing = ImageDraw.Draw(raster)
    drawing.text((20, 20), "0196 04      LOOP      INC B", fill="black")
    drawing.text((20, 50), "0197 10FD              DJNZ LOOP", fill="black")
    raster.save(image, format="PNG")
    return image.getvalue()


def mock_reads(monkeypatch, *responses):
    answers = iter(responses)
    monkeypatch.setattr(recognition, "pick", lambda _: ("http://vision.invalid", "test", "ollama"))
    monkeypatch.setattr(recognition, "call_infer", lambda *_, **__: json.dumps(next(answers)))


def test_verified_table_stores_typed_cells_and_translation(monkeypatch):
    rows = [["Operand", "Cycles"], ["(IX+d)", "19"], ["(HL)", "7"]]
    mock_reads(monkeypatch, {"rows": rows}, {
        "rows": rows, "translated_rows": [["Операнд", "Такты"], ["(IX+d)", "19"], ["(HL)", "7"]],
    })

    table = recognition.recognize_technical_region(scan(), "table", "Russian")
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    assert (table.row_count, table.column_count) == (3, 2)
    assert table.metadata["technical_recognition"]["confirmed_rows"] == 3
    tex = build_latex(doc, "Russian")
    assert "Такты" in tex and "(IX+d) & 19" in tex


@pytest.mark.parametrize("change_translated", [False, True])
def test_table_rejects_altered_numbers(monkeypatch, change_translated):
    rows = [["Operand", "Cycles"], ["(HL)", "7"]]
    bad = [["Operand", "Cycles"], ["(HL)", "9"]]
    mock_reads(monkeypatch, {"rows": rows}, {
        "rows": rows if change_translated else bad, "translated_rows": bad,
    })
    with pytest.raises(recognition.UnverifiedRecognition):
        recognition.recognize_technical_region(scan(), "table", "Russian")


@pytest.mark.parametrize("branch", ["10FC", "10FD"])
def test_listing_validates_encoded_branch_and_localizes_only_comments(monkeypatch, branch):
    lines = [["0196", "04", "LOOP", "INC B", "increment"],
             ["0197", branch, "", "DJNZ LOOP", "repeat"],
             ["0199", "C9", "", "RET", ""]]
    mock_reads(monkeypatch, {"lines": lines}, {
        "lines": lines, "translated_comments": ["увеличить", "повторить", ""],
    })
    if branch == "10FC":
        with pytest.raises(recognition.UnverifiedRecognition, match="Branch target"):
            recognition.recognize_technical_region(scan(), "z80_listing", "Russian")
        return
    listing = recognition.recognize_technical_region(scan(), "z80_listing", "Russian")
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[listing])])

    assert listing.metadata["technical_recognition"]["confirmed_rows"] == 3
    assert "increment" in listing.code_text
    tex = build_latex(doc, "Russian")
    assert "0196 04" in tex and "0197 10FD" in tex and "увеличить" in tex


def test_listing_rejects_disagreement_on_bytes(monkeypatch):
    rows = [["0100", "1600", "", "LD D,0", ""], ["0102", "C9", "", "RET", ""]]
    mock_reads(monkeypatch, {"lines": rows}, {"lines": [["0100", "1601", "", "LD D,1", ""], rows[-1]]})

    with pytest.raises(recognition.UnverifiedRecognition, match="two readings"):
        recognition.recognize_technical_region(scan(), "z80_listing")


def test_bookassembler_recognition_replaces_scan_and_survives_restart(tmp_path, monkeypatch):
    import pymupdf as fitz
    from fastapi.testclient import TestClient

    from src.adapters.pdf_adapter import PdfSourceAdapter
    from src.analyzers.pipeline import PipelineRunner
    from src.api.app import create_app

    bounds = NormalizedRect(.1, .1, .9, .8)
    scan_block = FigureBlock(
        visual_layout=VisualLayout(bounding_box=bounds, page_or_screen_index=0),
        metadata={"supersedes_ocr": ["old-code"], "reviewed_source_region": ["old-code"]},
    )
    caption = CaptionBlock(
        caption_text="Assembly listing",
        visual_layout=VisualLayout(bounding_box=NormalizedRect(.2, .85, .8, .88), page_or_screen_index=0),
    )
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[scan_block, caption])])
    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path / "kae"))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "ssd"))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    def parse(_adapter, _stream, source_uri):
        doc.source_uri = source_uri
        return doc

    monkeypatch.setattr(PdfSourceAdapter, "parse", parse)
    monkeypatch.setattr(PipelineRunner, "execute", lambda *_, **__: None)
    rows = [["0100", "1600", "", "LD D,0", "clear D"], ["0102", "C9", "", "RET", ""]]
    payload = {"page_index": 0, "bbox": [.1, .1, .9, .8], "kind": "z80_listing", "target_lang": "Russian"}
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((80, 100), "0100 1600  LD D,0")
        page.insert_text((80, 125), "0102 C9    RET")
        contents = pdf.tobytes()
    with TestClient(create_app()) as client:
        upload = client.post("/api/v1/documents/upload", files={"file": ("sample.pdf", contents, "application/pdf")})
        assert upload.status_code == 201
        job = "/api/v1/jobs/" + upload.json()["job_id"]
        for _ in range(50):
            if client.get(job + "/status").json()["status"] == "COMPLETED":
                break
            time.sleep(.05)
        else:
            pytest.fail("Test upload did not reach the completed state")
        mock_reads(monkeypatch, {"lines": rows}, {"lines": [["0100", "1601", "", "LD D,1", ""], rows[1]]})
        response = client.post(job + "/technical-recognition", json=payload)
        assert response.status_code == 422
        assert not scan_block.is_tombstoned
        mock_reads(monkeypatch, {"lines": rows}, {"lines": rows, "translated_comments": ["обнулить D", ""]})
        response = client.post(job + "/technical-recognition", json=payload)
        assert response.status_code == 200
        assert response.json()["confirmed_rows"] == 2
    with TestClient(create_app()) as client:
        result = client.get(job + "/result").json()["containers"][0]["children"]
    assert [block["type"] for block in result] == ["CodeBlock", "CaptionBlock"]
    assert result[0]["programming_language"] == "z80"
    assert result[0]["metadata"]["supersedes_ocr"] == [scan_block.id, "old-code"]
    assert "обнулить D" in result[0]["metadata"]["translations"]["Russian"]["target_text"]
