import os
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from src.assembler import latex_builder
from src.assembler.source_review import preserve_source_region
from src.assembler.translator import _sha
from src.krm.models import (
    CaptionBlock, CodeBlock, ContainerUnit, FormulaBlock, KnowledgeDocument, ListBlock,
    ListItemBlock, NormalizedRect,
    ParagraphBlock, StyledTextSpan, StyleDescriptor, TableBlock, TextLineInline,
    VisualLayout,
)


def test_preserving_source_region_hides_damaged_listing_and_keeps_caption(monkeypatch):
    area = NormalizedRect(0.1, 0.1, 0.9, 0.75)
    damaged = CodeBlock(code_text="OCR listing", visual_layout=VisualLayout(
        bounding_box=area, page_or_screen_index=2))
    caption = CaptionBlock(caption_text="Listing caption", visual_layout=VisualLayout(
        bounding_box=NormalizedRect(0.1, 0.8, 0.9, 0.85), page_or_screen_index=2))
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[damaged, caption])])
    scan = preserve_source_region(doc, 2, area)
    monkeypatch.setattr(latex_builder, "_crop_source_figure_png", lambda *a, **kw: "source.png")

    tex = latex_builder.build_latex(doc, "Russian")

    assert scan.metadata["reviewed_source_region"] == [damaged.id]
    assert damaged.is_tombstoned and not caption.is_tombstoned
    assert "source.png" in tex and "Listing caption" in tex
    assert "OCR listing" not in tex


@pytest.mark.parametrize("opcode", ["1600", "1601"])
def test_reviewed_listing_localizes_comments_without_changing_bytes(opcode):
    source = "0100 1600 LD D,0 ; Clear D"
    listing = CodeBlock(programming_language="z80", code_text=source, metadata={
        "translations": {"Russian": {
            "target_text": f"0100 {opcode} LD D,0 ; Обнулить D",
            "lineage": {"input_hash": _sha(source)},
            "transformation": {"agent_type": "editorial_review"},
        }},
    })
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[listing])])

    tex = latex_builder.build_latex(doc, "Russian")

    assert ("Обнулить D" in tex) == (opcode == "1600")
    assert (source in tex) == (opcode != "1600")
    assert "0100 1601" not in tex


def test_recognized_degree_uses_document_preamble():
    table_latex = r"\begin{tabular}{ll} Temperature & 25\degree C \end{tabular}"
    table = TableBlock(metadata={"latex": table_latex})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert r"\providecommand{\degree}{\ensuremath{{}^{\circ}}}" in tex
    assert table_latex in tex


@pytest.mark.parametrize(("style", "label"), [("alpha", r"\alph*)"), ("roman", r"\roman*.")])
def test_custom_enumeration_loads_its_package(style, label):
    paragraph = ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text="Пункт списка")])])
    items = ListBlock(list_style=style, items=[ListItemBlock(content=[paragraph])])
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[items])])

    tex = latex_builder.build_latex(doc, "Russian")

    assert r"\usepackage{enumitem}" in tex
    assert rf"\begin{{enumerate}}[label={label}]" in tex


@pytest.mark.parametrize("page_aware", [False, True])
def test_missing_math_and_han_glyphs_get_a_printable_font(page_aware):
    paragraph = ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text="⟦𝑥⟧ ∅ 伯")])])
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[paragraph])])

    tex = latex_builder.build_latex(doc, "Russian", page_aware=page_aware)

    assert r"\newfontfamily\kaeUnicodeMathFont{Latin Modern Math}" in tex
    assert r"\newfontfamily\kaeCjkFont{Noto Serif CJK SC}" in tex
    assert r"\newunicodechar{𝑥}{\kaeUnicodeGlyph{\kaeUnicodeMathFont}{1D465}}" in tex
    assert r"\newunicodechar{伯}{\kaeUnicodeGlyph{\kaeCjkFont}{4F2F}}" in tex

def test_recognized_table_wraps_reviewed_prose_column():
    table = TableBlock(metadata={"latex": r"\begin{tabular}{|l|l|} Name & Description \end{tabular}",
                                 "table_column_widths": [None, 0.65]})
    doc = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    assert r"\begin{tabular}{|l|p{0.650\linewidth}|}" in latex_builder.build_latex(doc, "Russian")


@pytest.mark.parametrize("environment", ["tabular", "tabular*", "longtable"])
def test_recognized_inline_tables_are_fit_to_line_width(environment):
    width = r"{\linewidth}" if environment == "tabular*" else ""
    table_latex = rf"\begin{{{environment}}}{width}{{ll}} Input & Output \end{{{environment}}}"
    table = TableBlock(metadata={"latex": table_latex})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert r"\ifdim\wd\kaeTableBox>\linewidth" in tex
    assert r"\resizebox*{!}{.94\textheight}{\usebox{\kaeTableBox}}" in tex
    assert table_latex in tex
    assert (f"\\kaeFitTable{{%\n{table_latex}" in tex) == (environment != "longtable")


def test_formula_array_adds_a_missing_column_without_removing_cells():
    rows = r"x & 2 \\ x + 1 & 3 & \mathrm{V}{:}0"
    formula = FormulaBlock(latex_expression=rf"\begin{{array}}{{|lr|}} {rows} \end{{array}}")
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[formula])])

    tex = latex_builder.build_latex(document)

    assert rf"\begin{{array}}{{|lrc|}} {rows} \end{{array}}" in tex


def test_formula_array_ignores_grouped_and_escaped_alignment_tokens():
    expression = r"\begin{array}{lr} x & \text{A \& B} \\ y & {a & b} \end{array}"
    formula = FormulaBlock(latex_expression=expression)
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[formula])])

    assert expression in latex_builder.build_latex(document)


def test_recognized_formula_omits_blank_paragraphs_inside_display_math():
    formula = FormulaBlock(latex_expression="x + y\n\n  \n= z")
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[formula])])

    assert "\\[\nx + y\n= z\n\\]" in latex_builder.build_latex(document)


def test_recognized_formula_wraps_bare_line_breaks_in_gathered_math():
    expression = r"x = 1 \\ y = 2"
    formula = FormulaBlock(latex_expression=expression)
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[formula])])

    tex = latex_builder.build_latex(document)

    assert f"\\begin{{gathered}}\n{expression}\n\\end{{gathered}}" in tex


def test_recognized_table_accounts_for_column_spans_when_adding_columns():
    rows = r"\multicolumn{2}{c}{Label} & Value \\ A & B & C"
    table_latex = rf"\begin{{tabular}}{{ll}} {rows} \end{{tabular}}"
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[
        TableBlock(metadata={"latex": table_latex})
    ])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert rf"\begin{{tabular}}{{llc}} {rows} \end{{tabular}}" in tex


def test_malformed_recognized_table_uses_source_crop_when_available(monkeypatch):
    expression = r"\begin{tabular}{ll}\nLabel & value \end{tabular}"
    table = TableBlock(metadata={"latex": expression})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])
    monkeypatch.setattr(latex_builder, "_crop_source_figure_png", lambda node: "table-crop.png")

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert "keepaspectratio]{table-crop.png}" in tex
    assert expression not in tex


def test_recognized_table_separates_consecutive_multicolumn_cells():
    left, right = r"\multicolumn{1}{c}{A}", r"\multicolumn{2}{c}{B C}"
    expression = rf"\begin{{tabular}}{{ll}} Key & {left} {right} \end{{tabular}}"
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[
        TableBlock(metadata={"latex": expression})
    ])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert rf"\begin{{tabular}}{{llcc}} Key & {left} & {right} \end{{tabular}}" in tex


def test_recognized_table_joins_a_line_break_in_hline():
    expression = "\\begin{tabular}{ll}\nKey & Value \\\\\\h\nline\n\\end{tabular}"
    table = TableBlock(metadata={"latex": expression})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert r"Key & Value \\\hline" in tex


def test_recognized_table_can_use_microseconds_in_a_text_cell():
    expression = r"\begin{tabular}{ll} Duration & 5 \mu s \end{tabular}"
    table = TableBlock(metadata={"latex": expression})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    assert r"5 \ensuremath{\mu} s" in latex_builder.build_latex(document, target_lang="Russian")


def test_translated_heading_does_not_insert_a_paragraph_in_section_command():
    section = ContainerUnit(title="Input and output", level=2, metadata={
        "translations": {"Russian": {"target_text": "Ввод\n\nи вывод"}},
    })
    document = KnowledgeDocument(root_containers=[section])

    assert r"\section{Ввод и вывод}" in latex_builder.build_latex(document, target_lang="Russian")


def test_translated_caption_uses_paragraph_safe_italics():
    caption = CaptionBlock(caption_text="Figure 1", metadata={
        "translations": {"Russian": {"target_text": "Рис. 1\n\nОписание"}},
    })
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[caption])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert "\\itshape Рис. 1\n\nОписание\\par" in tex


def test_bold_translated_text_can_contain_multiple_paragraphs():
    paragraph = ParagraphBlock(
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Register contents")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.2),
            style=StyleDescriptor(is_bold=True),
        ),
        metadata={"translations": {"Russian": {"target_text": "Регистр\n\nСодержимое"}}},
    )
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[paragraph])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert "\\bfseries Регистр\n\nСодержимое\\par" in tex


@pytest.mark.parametrize("failed_pass", [1, 2])
@pytest.mark.parametrize("previous_build", [False, True])
def test_failed_pass_never_publishes_partial_pdf(monkeypatch, tmp_path, failed_pass, previous_build):
    target = tmp_path / "book.pdf"
    previous = b"%PDF-1.5\nPrevious successful build"
    if previous_build:
        target.write_bytes(previous)
    calls = []

    def run(command, *, cwd, env, **_kwargs):
        staging = Path(cwd)
        assert Path(command[-1]) == tmp_path / "book.tex"
        assert Path(env["TEXINPUTS"].split(os.pathsep)[0]) == tmp_path
        calls.append(staging)
        (staging / target.name).write_bytes(b"%PDF-1.5\nIncomplete")
        (staging / "book.log").write_text("XeLaTeX diagnostic")
        return CompletedProcess(command, int(len(calls) == failed_pass), stdout=b"Compile diagnostic")

    monkeypatch.setattr(latex_builder.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=rf"pass {failed_pass} failed \(exit code 1\).*\nCompile diagnostic"):
        latex_builder.compile_xelatex("book.tex", str(tmp_path))

    assert len(calls) == failed_pass
    assert len(set(calls)) == 1
    assert not calls[0].exists()
    assert (tmp_path / "book.log").read_text() == "XeLaTeX diagnostic"
    if previous_build:
        assert target.read_bytes() == previous
    else:
        assert not target.exists()


def test_previous_pdf_cannot_make_missing_output_succeed(monkeypatch, tmp_path):
    target = tmp_path / "book.pdf"
    target.write_bytes(b"previous")
    monkeypatch.setattr(
        latex_builder.subprocess, "run", lambda command, **_: CompletedProcess(command, 0, stdout=b"")
    )

    with pytest.raises(RuntimeError, match="did not produce a PDF"):
        latex_builder.compile_xelatex("book.tex", str(tmp_path))

    assert target.read_bytes() == b"previous"
