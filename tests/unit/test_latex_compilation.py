import os
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from src.assembler import latex_builder
from src.krm.models import ContainerUnit, KnowledgeDocument, TableBlock


def test_recognized_degree_uses_document_preamble():
    table_latex = r"\begin{tabular}{ll} Temperature & 25\degree C \end{tabular}"
    table = TableBlock(metadata={"latex": table_latex})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert r"\providecommand{\degree}{\ensuremath{{}^{\circ}}}" in tex
    assert table_latex in tex


@pytest.mark.parametrize("environment", ["tabular", "tabular*", "longtable"])
def test_recognized_inline_tables_are_fit_to_line_width(environment):
    width = r"{\linewidth}" if environment == "tabular*" else ""
    table_latex = rf"\begin{{{environment}}}{width}{{ll}} Input & Output \end{{{environment}}}"
    table = TableBlock(metadata={"latex": table_latex})
    document = KnowledgeDocument(root_containers=[ContainerUnit(children=[table])])

    tex = latex_builder.build_latex(document, target_lang="Russian")

    assert r"\ifdim\wd\kaeTableBox>\linewidth" in tex
    assert table_latex in tex
    assert (f"\\kaeFitTable{{%\n{table_latex}" in tex) == (environment != "longtable")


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
