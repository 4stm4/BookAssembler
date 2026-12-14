"""Unit tests for structured logic diagram reconstruction (JSON netlist -> Mermaid + TikZ + KG)."""

import json
import pytest

from src.assembler.diagram_reconstructor import (
    apply_diagram_label_localization,
    apply_diagram_reconstruction,
    has_diagram_translation,
    model_to_mermaid,
    model_to_tikz,
    normalize_diagram_model,
    reconstruct_diagram,
)
from src.assembler.diagram_labels import label_candidates
from src.assembler.latex_builder import build_latex
from src.graph.knowledge_graph import KnowledgeGraph
from src.krm.models import (
    CaptionBlock,
    ContainerUnit,
    DiagramBlock,
    KnowledgeDocument,
    NormalizedRect,
    VisualLayout,
)


def _sample_raw_model():
    return {
        "title": "Логическая схема Intel 3212",
        "diagram_type": "logic_schematic",
        "summary": "8-разрядная защёлка с управлением стробом STB и выходом с тремя состояниями.",
        "nodes": [
            {"id": "di_0", "label": "DI_1..DI_8", "kind": "input", "gate": None},
            {"id": "stb", "label": "STB & MD", "kind": "gate", "gate": "AND"},
            {"id": "latch 1", "label": "8-бит защёлка", "kind": "register", "gate": "D-FF"},
            {"id": "do_0", "label": "DO_1..DO_8", "kind": "output", "gate": None},
        ],
        "edges": [
            {"from": "di_0", "to": "latch 1", "label": "8 бит данных"},
            {"from": "stb", "to": "latch 1", "label": "CLK/STB"},
            {"from": "latch 1", "to": "do_0", "label": "3-state"},
            {"from": "latch 1", "to": "latch 1", "label": "self-loop ignored"},
            {"from": "do_0", "to": "stb", "label": "INT_FB"},
        ],
        "signals": [
            {"name": "STB", "direction": "in", "description": "Строб записи данных"},
            {"name": "INT*", "direction": "out", "description": "Запрос прерывания"},
            {"name": "STB", "direction": "in", "description": "Дубликат игнорируется"},
            {"name": "CLK_INT", "direction": "bogus", "description": "Внутренний такт"},
        ],
    }


@pytest.mark.parametrize("reply,expected", [(None, "failed"), ({"not_a_diagram": True}, "not_diagrams")])
def test_bulk_reconstruction_keeps_saved_model_on_unsuccessful_retry(tmp_path, monkeypatch, reply, expected):
    import pymupdf
    from fastapi.testclient import TestClient
    from src.api.app import create_app

    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "uploads"))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    upload_dir = tmp_path / "uploads" / "diagram-job"
    upload_dir.mkdir(parents=True)
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(upload_dir / "diagram.pdf")

    diagram = {
        "id": "diagram",
        "type": "DiagramBlock",
        "page_index": 0,
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "metadata": {"diagram_model": normalize_diagram_model(_sample_raw_model())},
    }
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "diagram-job.json").write_text(json.dumps({
        "_source_uri": "upload://diagram.pdf",
        "containers": [{"id": "root", "type": "ContainerUnit", "children": [diagram]}],
    }))
    monkeypatch.setattr(
        "src.assembler.diagram_reconstructor.reconstruct_diagram", lambda *_args, **_kwargs: reply,
    )
    with TestClient(create_app()) as client:
        response = client.post("/api/v1/jobs/diagram-job/diagrams/reconstruct-all", json={"force": True})
        assert response.status_code == 200
        assert response.json()[expected] == 1
        assert response.json()["reconstructed"] == 0
        [restored] = client.get("/api/v1/jobs/diagram-job/result").json()["containers"][0]["children"]
        assert restored["metadata"]["diagram_model"] == diagram["metadata"]["diagram_model"]


def test_normalize_diagram_model_sanitizes_ids_edges_and_signals():
    model = normalize_diagram_model(_sample_raw_model(), caption="Fallback")
    assert model["title"] == "Логическая схема Intel 3212"
    assert model["diagram_type"] == "logic_schematic"
    assert len(model["nodes"]) == 4
    node_ids = [n["id"] for n in model["nodes"]]
    assert "latch_1" in node_ids
    # Self-loop removed, feedback edge kept
    assert len(model["edges"]) == 4
    assert all(e["from"] != e["to"] for e in model["edges"])
    assert any(e["from"] == "di_0" and e["to"] == "latch_1" for e in model["edges"])
    # Duplicate signal removed, invalid direction normalized to internal
    assert len(model["signals"]) == 3
    sig_map = {s["name"]: s["direction"] for s in model["signals"]}
    assert sig_map == {"STB": "in", "INT*": "out", "CLK_INT": "internal"}


def test_model_to_mermaid_is_deterministic_and_valid():
    model = normalize_diagram_model(_sample_raw_model())
    mmd = model_to_mermaid(model)
    assert mmd.startswith("flowchart LR\n")
    assert 'di_0(["DI_1..DI_8"])' in mmd
    assert 'stb{{"STB & MD (AND)"}}' in mmd
    assert 'latch_1[["8-бит защёлка (D-FF)"]]' in mmd
    assert 'di_0 -->|"8 бит данных"| latch_1' in mmd


def test_structured_group_retains_register_members_in_both_vector_representations():
    raw = _sample_raw_model()
    raw["nodes"][2]["members"] = ["Регистр A", "Регистр B"]
    model = normalize_diagram_model(raw)

    assert model["nodes"][2]["members"] == ["Регистр A", "Регистр B"]
    assert "Регистр A / Регистр B" in model_to_mermaid(model)
    assert r"Регистр A\\Регистр B" in model_to_tikz(model)


def test_model_to_tikz_escapes_special_chars_and_uses_valid_pgf_styles():
    model = normalize_diagram_model(_sample_raw_model())
    tikz = model_to_tikz(model)
    assert r"\begin{tikzpicture}" in tikz
    assert r"\end{tikzpicture}" in tikz
    assert "box_node/.style=" in tikz
    assert "text width=}" not in tikz
    # Special LaTeX characters escaped
    assert r"DI\_1..DI\_8" in tikz
    assert r"STB \& MD [AND]" in tikz
    # Feedback edge places label before destination coordinate on `to[...]`
    assert r"to[out=-90,in=-90,looseness=0.55] node[midway, below, edge_lbl] {INT\_FB} (stb.south);" in tikz


def test_reviewed_tikz_routes_long_and_feedback_edges_past_intermediate_boxes():
    raw = _sample_raw_model()
    raw["edges"].append({"from": "di_0", "to": "do_0"})
    tikz = model_to_tikz(normalize_diagram_model(raw), route_outside=True)

    assert r"(do_0.south east |- edge-lane-3)" in tikz
    assert r"(stb.south west |- edge-lane-3) -- (stb.south west)" in tikz
    assert r"(di_0.north east |- edge-lane-4)" in tikz
    assert r"(do_0.north west |- edge-lane-4) -- (do_0.north west)" in tikz


def test_reconstruct_diagram_caches_result_and_respects_force(tmp_path, monkeypatch):
    from src.assembler import diagram_reconstructor as dr
    from src.agents import router

    monkeypatch.setattr(dr, "_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(router, "pick", lambda role: ("http://llm:4000", "glm-5.3-flash", "openai"))

    calls = []

    def fake_infer(host, task, image_png=None, prompt="", kind="", model=None, timeout=120, attempts=1, max_new_tokens=2048):
        calls.append((host, task, kind, model))
        return "```json\n" + json.dumps(_sample_raw_model(), ensure_ascii=False) + "\n```"

    monkeypatch.setattr(router, "call_infer", fake_infer)

    res1 = reconstruct_diagram(b"fake-png-bytes", labels=["STB", "DI1"], caption="Logic Diagram")
    assert res1 is not None
    assert res1["agent_model"] == "glm-5.3-flash"
    assert res1["mermaid"].startswith("flowchart LR")
    assert r"\begin{tikzpicture}" in res1["tikz"]
    assert len(calls) == 1

    # Cache hit: no second LLM call
    res2 = reconstruct_diagram(b"fake-png-bytes", labels=["STB", "DI1"], caption="Logic Diagram")
    assert res2 is not None
    assert res2["tikz"] == res1["tikz"]
    assert len(calls) == 1

    # force=True bypasses cache
    res3 = reconstruct_diagram(
        b"fake-png-bytes", labels=["STB", "DI1"], caption="Logic Diagram", force=True
    )
    assert res3 is not None
    assert len(calls) == 2


def test_explicit_topology_review_saves_the_checked_edges(tmp_path, monkeypatch):
    from src.agents import router
    from src.assembler import diagram_reconstructor as dr

    draft = _sample_raw_model()
    revised = _sample_raw_model()
    revised["edges"] = [edge for edge in revised["edges"] if edge["from"] != edge["to"]]
    revised["edges"][0] = {"from": "di_0", "to": "stb", "label": "DI"}
    replies = iter([draft, revised])
    prompts = []

    def read(*_args, prompt, **_kwargs):
        prompts.append(prompt)
        return json.dumps(next(replies))

    monkeypatch.setattr(dr, "_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(router, "pick", lambda _: ("http://vision.invalid", "test", "ollama"))
    monkeypatch.setattr(router, "call_infer", read)

    result = reconstruct_diagram(b"image", review_topology=True)

    assert result and result["topology_reviewed"] and result["vector_output"]
    assert result["model"]["edges"][0] == revised["edges"][0]
    assert "printed arrowhead" in prompts[1]
    assert "di_0 -->" in result["mermaid"]


def test_apply_diagram_reconstruction_updates_metadata_and_kg():
    block = DiagramBlock(
        id="diag_1",
        caption_text="Intel 3212 Logic",
        labels=["STB"],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.5),
            page_or_screen_index=0,
        ),
    )
    model = normalize_diagram_model(_sample_raw_model())
    result = {
        "model": model,
        "mermaid": model_to_mermaid(model),
        "tikz": model_to_tikz(model),
        "summary": model["summary"],
        "agent_model": "glm-5.3-flash",
    }
    kg = KnowledgeGraph()
    apply_diagram_reconstruction(block, result, kg=kg)

    assert block.metadata["diagram_model"] == model
    assert block.metadata["diagram_mermaid"].startswith("flowchart LR")
    assert r"\begin{tikzpicture}" in block.metadata["diagram_tikz"]
    assert block.metadata["diagram_summary"] == model["summary"]
    assert block.metadata["diagram_agent_model"] == "glm-5.3-flash"
    assert block.metadata["diagram_verified"] is False

    entity_names = {e.name for e in kg._entities.values()}
    assert "STB" in entity_names
    assert "INT*" in entity_names
    assert "8-бит защёлка" in entity_names


def test_latex_builder_uses_reconstructed_tikz_only_for_translated_target():
    model = normalize_diagram_model(_sample_raw_model())
    block = DiagramBlock(
        id="diag_2",
        caption_text="Logic Diagram",
        labels=["STB", "DI1"],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.1, 0.2, 0.9, 0.6),
            page_or_screen_index=0,
        ),
        metadata={
            "diagram_model": model,
            "diagram_tikz": model_to_tikz(model),
            "diagram_summary": model["summary"],
            "translations": {"Russian": {"target_text": "Логическая схема"}},
        },
    )
    doc = KnowledgeDocument(
        title="Intel 3212",
        root_containers=[ContainerUnit(title="Section 1", children=[block])],
    )

    tex_ru = build_latex(doc, target_lang="Russian", page_aware=False)
    assert r"\usetikzlibrary{arrows.meta}" in tex_ru
    assert r"\resizebox{\linewidth}{!}{\usebox0}" in tex_ru
    assert r"8-разрядная защёлка" in tex_ru
    assert r"Логическая схема" in tex_ru

    tex_src = build_latex(doc, target_lang="", page_aware=False)
    assert r"\resizebox{\linewidth}{!}{\usebox0}" not in tex_src
    assert r"8-разрядная защёлка" not in tex_src


def test_explicit_reconstruction_replaces_label_overlay_with_inline_tikz(tmp_path, monkeypatch):
    from src.assembler import latex_builder

    model = normalize_diagram_model(_sample_raw_model())
    block = DiagramBlock(caption_text="Register bank", metadata={
        "printed_ink": {"box": [0.1, 0.2, 0.9, 0.6], "shape": [4, 4], "runs": [[0, 0, 3]]},
        "diagram_label_localizations": {"ru": {"labels": []}},
    })
    caption = CaptionBlock(caption_text="Register bank", metadata={
        "translations": {"Russian": {"target_text": "Блок регистров"}},
    })
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[block, caption])])

    def unexpected_image(*_args):
        pytest.fail("Explicit vector reconstruction tried to include an image")

    monkeypatch.setattr(latex_builder, "_render_figure_ink_png", unexpected_image)
    monkeypatch.setattr("src.assembler.diagram_reconstructor.render_dot_pdf", unexpected_image)
    apply_diagram_reconstruction(block, {
        "model": model, "tikz": model_to_tikz(model, route_outside=True),
        "target_lang": "Russian", "vector_output": True,
    })

    assert has_diagram_translation(block, "Russian")
    tex = build_latex(doc, "Russian", page_aware=False, asset_dir=str(tmp_path))
    assert r"\draw[->, thick" in tex
    assert r"\providecommand{\kaeDiagramWord}[2]" in tex
    assert r"\kaeDiagramWord{2.5cm}{защёлка}" in tex
    assert r"\includegraphics" not in tex
    assert "Register bank" not in tex
    assert tex.count("Блок регистров") == 1
    assert block.metadata["diagram_label_localizations"]["ru"] == {"labels": []}

    apply_diagram_label_localization(block, "German", {"labels": []})
    assert has_diagram_translation(block, "Russian")
    apply_diagram_label_localization(block, "ru", {"labels": []})
    assert not has_diagram_translation(block, "Russian")


@pytest.mark.parametrize("model, has_inline_title", [({}, True), ({"title": ""}, False)])
def test_reconstructed_diagram_can_leave_title_to_the_caption(model, has_inline_title):
    block = DiagramBlock(caption_text="External caption", metadata={
        "diagram_model": model,
        "diagram_tikz": r"\begin{tikzpicture}\node {Начало};\end{tikzpicture}",
    })
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[block])])

    tex = build_latex(doc, target_lang="Russian")

    assert r"\node {Начало}" in tex
    assert ("External caption" in tex) is has_inline_title


def test_label_translation_keeps_source_ink_and_rejects_boxes_crossing_a_wire():
    runs = [[13, 12, 16], [14, 12, 16], [45, 35, 90]]
    block = DiagramBlock(
        labels=[{"text": "Data Flow", "x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.2},
                {"text": "Crossing wire", "x0": 0.5, "y0": 0.4, "x1": 0.8, "y1": 0.5}],
        metadata={"printed_ink": {"shape": [100, 100], "box": [0, 0, 1, 1], "runs": runs}},
    )
    candidates = label_candidates(block)
    assert list(candidates) == [0]
    block.metadata["diagram_label_localizations"] = {"Russian": {"labels": [
        {"index": 0, "text": "Поток данных", **candidates[0]},
    ]}}
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[block])])

    translated = build_latex(doc, "Russian")
    source = build_latex(doc, "")

    assert r"\strut\sffamily Поток данных" in translated
    assert "Поток данных" not in source
    assert block.metadata["printed_ink"]["runs"] == runs


def test_diagram_vectorizer_router_vision_fallback(monkeypatch):
    import numpy as np
    from src.assembler import diagram_vectorizer as dv
    from src.agents import router

    monkeypatch.setattr(router, "pick", lambda role: ("http://llm:4000", "glm-5.3-flash", "openai"))
    monkeypatch.setattr(
        router,
        "call_infer",
        lambda *a, **k: "```latex\n\\begin{tikzpicture}\n\\draw (0,0) -- (1,1);\n\\end{tikzpicture}\n```",
    )
    img = np.full((32, 32, 3), 255, dtype=np.uint8)
    out = dv._router_vision_tikz(img, [(0, 0, 10, 10)], {0: "A"}, {0: "B"})
    assert out is not None
    assert out.startswith(r"\begin{tikzpicture}")
    assert out.endswith(r"\end{tikzpicture}")


def test_translated_diagram_page_uses_reflow_not_overlay():
    from src.assembler.page_assembler import assemble_pages
    from src.krm.models import ParagraphBlock, StyledTextSpan, TextLineInline

    model = normalize_diagram_model(_sample_raw_model())
    para = ParagraphBlock(
        id="p1",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Original paragraph")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.05, 0.2, 0.4, 0.4),
            page_or_screen_index=0,
        ),
        metadata={
            "page_role": "diagram",
            "translations": {"Russian": {"target_text": "Переведённый абзац"}},
        },
    )
    diag = DiagramBlock(
        id="d1",
        caption_text="Logic",
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.05, 0.5, 0.95, 0.9),
            page_or_screen_index=0,
        ),
        metadata={
            "page_role": "diagram",
            "diagram_model": model,
            "diagram_tikz": model_to_tikz(model),
            "diagram_summary": model["summary"],
        },
    )
    p2 = ParagraphBlock(
        id="p2",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Second page")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.05, 0.1, 0.9, 0.2),
            page_or_screen_index=1,
        ),
        metadata={"translations": {"Russian": {"target_text": "Вторая страница"}}},
    )
    doc = KnowledgeDocument(
        title="Intel 3212",
        root_containers=[ContainerUnit(title="doc", children=[para, diag, p2])],
    )

    ru = assemble_pages(doc, target_lang="Russian")
    assert "remember picture, overlay" not in ru
    assert "Переведённый абзац" in ru
    assert r"\resizebox{\linewidth}{!}{\usebox0}" in ru
    assert r"\clearpage" in ru
    assert "Вторая страница" in ru
    assert r"\textbf{Сигнал}" in ru

    src = assemble_pages(doc, target_lang="")
    assert "remember picture, overlay" in src


def test_model_to_dot_generates_clean_short_edge_labels():
    from src.assembler.diagram_reconstructor import model_to_dot

    raw = _sample_raw_model()
    raw["edges"][0]["label"] = "DI1-DI8 (очень длинное пояснение которое не должно перекрывать узлы)"
    model = normalize_diagram_model(raw)
    dot = model_to_dot(model)
    assert "digraph G {" in dot
    assert "overlap=false" in dot
    assert "peripheries=2" in dot
    assert 'label=" DI1-DI8 "' in dot
    assert "очень длинное" not in dot


def test_translated_paragraph_does_not_center_or_flushright_columns():
    from src.krm.models import ParagraphBlock, StyledTextSpan, TextLineInline

    mid_col = ParagraphBlock(
        id="p_mid",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Middle column body text here.")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.35, 0.2, 0.65, 0.4),
            page_or_screen_index=0,
        ),
        metadata={"translations": {"Russian": {"target_text": "Текст средней колонки здесь."}}},
    )
    right_col = ParagraphBlock(
        id="p_right",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Right column body text here.")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.68, 0.2, 0.96, 0.4),
            page_or_screen_index=0,
        ),
        metadata={"translations": {"Russian": {"target_text": "Текст правой колонки здесь."}}},
    )
    doc = KnowledgeDocument(
        title="Spec",
        root_containers=[ContainerUnit(title="S", children=[mid_col, right_col])],
    )
    tex = build_latex(doc, target_lang="Russian", page_aware=False)
    assert "Текст средней колонки здесь." in tex
    assert "Текст правой колонки здесь." in tex
    assert "\\begin{flushright}" not in tex
    assert "\\begin{center}\nТекст средней" not in tex


def test_translated_multi_column_page_renders_with_multicols():
    from src.assembler.page_assembler import assemble_pages
    from src.krm.models import ParagraphBlock, StyledTextSpan, TextLineInline

    c1 = ParagraphBlock(
        id="col1",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Left column body paragraph text here.")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.05, 0.2, 0.33, 0.5),
            page_or_screen_index=0,
        ),
        metadata={"translations": {"Russian": {"target_text": "Полный текст первого столбика описания микросхемы."}}},
    )
    c2 = ParagraphBlock(
        id="col2",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Second column body paragraph text here.")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.36, 0.2, 0.64, 0.5),
            page_or_screen_index=0,
        ),
        metadata={"translations": {"Russian": {"target_text": "Полный текст второго столбика характеристик."}}},
    )
    c3 = ParagraphBlock(
        id="col3",
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Third column body paragraph text here.")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.68, 0.2, 0.95, 0.5),
            page_or_screen_index=0,
        ),
        metadata={"translations": {"Russian": {"target_text": "Полный текст третьего столбика работы схемы."}}},
    )
    doc = KnowledgeDocument(
        title="Intel 3212",
        root_containers=[ContainerUnit(title="doc", semantic_type="document", children=[c1, c2, c3])],
    )
    out = assemble_pages(doc, target_lang="Russian")
    assert "\\begin{multicols}{3}" in out
    assert "\\end{multicols}" in out
    assert out.index("первого столбика") < out.index("второго столбика") < out.index("третьего столбика")
