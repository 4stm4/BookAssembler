"""Tests for src/assembler/page_assembler — page-aware document reconstruction."""
import pytest
from src.assembler.page_assembler import (
    PageSlot,
    assemble_pages,
    group_by_page,
    _render_positional,
    _render_reflow,
    page_layout_map,
)
from src.krm.models import (
    BibEntryBlock,
    BlankPageBlock,
    CalloutBlock,
    CaptionBlock,
    CodeBlock,
    ContainerUnit,
    DOCUMENT_CONTAINER,
    FormulaBlock,
    IndexEntryBlock,
    KnowledgeDocument,
    NormalizedRect,
    ParagraphBlock,
    StyledTextSpan,
    TextLineInline,
    TitlePageBlock,
    TocEntryBlock,
    VisualLayout,
)


def _para(text: str, page: int = 0, x0: float = 0.1, y0: float = 0.1,
          x1: float = 0.9, y1: float = 0.15) -> ParagraphBlock:
    p = ParagraphBlock(
        inlines=[TextLineInline(spans=[StyledTextSpan(text=text)])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(x0, y0, x1, y1),
            page_or_screen_index=page,
        ),
    )
    return p


def _doc(*containers: ContainerUnit) -> KnowledgeDocument:
    return KnowledgeDocument(
        title="Test",
        root_containers=list(containers),
    )


def _paras(slot):
    return [b for b in slot.blocks if isinstance(b, ParagraphBlock)]


def test_reconstructed_contents_links_to_source_page_destination():
    entry = TocEntryBlock(entry_text="Registers", target_page=3, page_label="12",
                         visual_layout=_para("", page=0).visual_layout)
    missing = TocEntryBlock(entry_text="Missing", target_page=4, page_label="13",
                           visual_layout=_para("", page=0, y0=0.2, y1=0.3).visual_layout)
    doc = _doc(ContainerUnit(children=[entry, missing, _para("Target", page=3)]))
    doc.metadata = {"toc_folio_note": {"Russian": "Номера печатного издания"}}

    tex = assemble_pages(doc, target_lang="Russian")

    assert r"\bookmark[dest=kae-page-3,level=0]{Registers}" in tex
    assert r"\hyperlink{kae-page-3}{Registers ... 12}" in tex
    assert r"\hypertarget{kae-page-3}{}" in tex
    assert "kae-page-4" not in tex
    assert tex.count("Номера печатного издания") == 1


def test_reviewed_index_links_only_references_found_in_original_text():
    first = TocEntryBlock(entry_text="Registers", target_page=3, page_label="13",
                          visual_layout=_para("", page=0).visual_layout)
    second = TocEntryBlock(entry_text="Flags", target_page=4, page_label="14",
                           visual_layout=_para("", page=0, y0=0.2, y1=0.3).visual_layout)
    index = _para("Working register — 13", page=2)
    index.metadata = {"translations": {"Russian": {"target_text": "Регистр — 13"}}}
    doc = _doc(ContainerUnit(children=[first, second, index, _para("Target", page=3),
                                        _para("Other target", page=4)]))
    doc.metadata = {"reviewed_index_pages": [2]}

    assert r"Регистр — \hyperlink{kae-page-3}{13}" in assemble_pages(doc, "Russian")
    index.metadata["translations"]["Russian"]["target_text"] = "Регистр — 14"
    assert r"Регистр — \hyperlink" not in assemble_pages(doc, "Russian")


class TestGroupByPage:
    def test_groups_blocks_by_page(self):
        c = ContainerUnit(title="ch1", children=[
            _para("A", page=0, y0=0.5, y1=0.6),
            _para("B", page=0, y0=0.1, y1=0.2),
            _para("C", page=1),
        ])
        pages = group_by_page(_doc(c))
        assert 0 in pages
        assert 1 in pages
        assert len(_paras(pages[0])) == 2
        assert len(_paras(pages[1])) == 1

    def test_sorted_by_y0(self):
        c = ContainerUnit(title="ch1", children=[
            _para("Bottom", page=0, y0=0.8, y1=0.9),
            _para("Top", page=0, y0=0.1, y1=0.2),
        ])
        pages = group_by_page(_doc(c))
        texts = [b.inlines[0].spans[0].text for b in _paras(pages[0])]
        assert texts == ["Top", "Bottom"]

    def test_tombstoned_excluded(self):
        p = _para("Gone", page=0)
        p.is_tombstoned = True
        c = ContainerUnit(title="ch1", children=[p, _para("Here", page=0)])
        pages = group_by_page(_doc(c))
        assert len(_paras(pages[0])) == 1

    def test_container_heading_placed_on_first_content_page(self):
        c = ContainerUnit(title="ch1", level=1, children=[_para("Body", page=3)])
        pages = group_by_page(_doc(c))
        assert 3 in pages
        assert any(isinstance(b, ContainerUnit) for b in pages[3].blocks)

    def test_container_heading_sorts_above_its_content(self):
        c = ContainerUnit(title="ch1", level=1, children=[
            _para("Body", page=0, y0=0.05, y1=0.1),
        ])
        pages = group_by_page(_doc(c))
        assert isinstance(pages[0].blocks[0], ContainerUnit)

    def test_block_without_layout_not_dropped(self):
        orphan = ParagraphBlock(
            inlines=[TextLineInline(spans=[StyledTextSpan(text="No layout")])]
        )
        c = ContainerUnit(title="ch", children=[_para("Anchor", page=2), orphan])
        pages = group_by_page(_doc(c))
        texts = [b.inlines[0].spans[0].text for b in _paras(pages[2])]
        assert "No layout" in texts

    def test_title_page_role(self):
        tp = TitlePageBlock(
            book_title="My Book", page_role="cover",
            inlines=[TextLineInline(spans=[StyledTextSpan(text="My Book")])],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.2, 0.3, 0.8, 0.5),
                page_or_screen_index=0,
            ),
        )
        c = ContainerUnit(title="front", children=[tp])
        pages = group_by_page(_doc(c))
        assert pages[0].role == "cover"

    def test_toc_page_role(self):
        toc = TocEntryBlock(
            entry_text="Chapter 1", target_page=5,
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.15),
                page_or_screen_index=2,
            ),
        )
        c = ContainerUnit(title="toc", children=[toc])
        pages = group_by_page(_doc(c))
        assert pages[2].role == "toc"

    def test_blank_page_role(self):
        bp = BlankPageBlock(
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                page_or_screen_index=3,
            ),
        )
        c = ContainerUnit(title="blank", children=[bp])
        pages = group_by_page(_doc(c))
        assert pages[3].role == "blank"


class TestRenderPositional:
    def test_tikz_output(self):
        tp = TitlePageBlock(
            book_title="Hello", page_role="title",
            inlines=[TextLineInline(spans=[StyledTextSpan(text="Hello World")])],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.2, 0.3, 0.8, 0.5),
                page_or_screen_index=0,
            ),
        )
        slot = PageSlot(page_index=0, role="title", blocks=[tp])
        out = _render_positional(slot, "")
        assert "tikzpicture" in out
        assert "Hello World" in out
        assert "clearpage" in out

    def test_toc_positional(self):
        toc = TocEntryBlock(
            entry_text="Introduction", target_page=4,
            chapter_number="1",
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.2, 0.9, 0.25),
                page_or_screen_index=1,
            ),
        )
        slot = PageSlot(page_index=1, role="toc", blocks=[toc])
        out = _render_positional(slot, "")
        assert "Introduction" in out
        assert "tikzpicture" in out


class TestRenderReflow:
    def test_paragraph_reflow(self):
        slot = PageSlot(page_index=0, role="text", blocks=[
            _para("First paragraph"),
            _para("Second paragraph", y0=0.3, y1=0.4),
        ])
        out = _render_reflow(slot, "")
        assert "First paragraph" in out
        assert "Second paragraph" in out

    def test_code_block(self):
        cb = CodeBlock(
            code_text="print('hello')",
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.3),
                page_or_screen_index=0,
            ),
        )
        slot = PageSlot(page_index=0, role="text", blocks=[cb])
        out = _render_reflow(slot, "")
        assert "verbatim" in out
        assert "print('hello')" in out

    def test_formula_block(self):
        fb = FormulaBlock(
            latex_expression="E = mc^2",
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.2),
                page_or_screen_index=0,
            ),
        )
        slot = PageSlot(page_index=0, role="text", blocks=[fb])
        out = _render_reflow(slot, "")
        assert "E = mc^2" in out


class TestAssemblePages:
    def test_mixed_pages(self):
        tp = TitlePageBlock(
            book_title="Book", page_role="title",
            inlines=[TextLineInline(spans=[StyledTextSpan(text="My Book")])],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.2, 0.3, 0.8, 0.5),
                page_or_screen_index=0,
            ),
        )
        text = _para("Content here", page=1)
        blank = BlankPageBlock(
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                page_or_screen_index=2,
            ),
        )
        c = ContainerUnit(title="all", children=[tp, text, blank])
        doc = _doc(c)
        out = assemble_pages(doc)
        assert "tikzpicture" in out
        assert "My Book" in out
        assert "Content here" in out
        assert "clearpage" in out

    def test_page_order_preserved(self):
        p1 = _para("Page one", page=0)
        p2 = _para("Page two", page=1)
        p3 = _para("Page three", page=2)
        c = ContainerUnit(title="ch", children=[p3, p1, p2])
        doc = _doc(c)
        out = assemble_pages(doc)
        idx1 = out.index("Page one")
        idx2 = out.index("Page two")
        idx3 = out.index("Page three")
        assert idx1 < idx2 < idx3

    def test_container_heading_rendered(self):
        """Regression: page-aware mode emitted zero \\chapter/\\section."""
        c = ContainerUnit(title="Introduction", level=1, children=[_para("Body", page=0)])
        out = assemble_pages(_doc(c))
        assert "\\chapter{Introduction}" in out

    def test_the_document_s_own_container_sets_no_heading(self):
        """An adapter's wrapper round a document's content stands for the
        document: set as a heading, a scan's first page opened with
        "Chapter 1" and its file's name."""
        root = ContainerUnit(title="intel3000_2-17", level=1, semantic_type=DOCUMENT_CONTAINER,
                             children=[_para("Body", page=0)])
        out = assemble_pages(_doc(root))
        assert "intel3000" not in out
        assert "\\chapter" not in out
        assert "Body" in out

    def test_callout_body_rendered(self):
        """Regression: only the mdframed shell was emitted, content was dropped."""
        inner = _para("Callout body text", page=0)
        callout = CalloutBlock(
            kind="note", label="Note", content=[inner],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.3),
                page_or_screen_index=0,
            ),
        )
        c = ContainerUnit(title="ch", children=[callout])
        out = assemble_pages(_doc(c))
        assert "mdframed" in out
        assert "Callout body text" in out

    def test_bibliography_rendered(self):
        """Regression: BibEntryBlock had no branch and vanished."""
        entry = BibEntryBlock(
            raw_text="Knuth, TAOCP", cite_key="knuth",
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.15),
                page_or_screen_index=7,
            ),
        )
        bib = ContainerUnit(title="References", level=1,
                            semantic_type="bibliography", children=[entry])
        out = assemble_pages(_doc(bib))
        assert "thebibliography" in out
        assert "Knuth, TAOCP" in out

    def test_index_entry_rendered(self):
        idx = IndexEntryBlock(
            term="PDP-11", page_refs=["12", "45"],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.15),
                page_or_screen_index=0,
            ),
        )
        c = ContainerUnit(title="ch", children=[idx])
        out = assemble_pages(_doc(c))
        assert "PDP-11" in out

    def test_code_on_positional_page_stays_verbatim(self):
        """RFC 0007 §5.2: code must not be escaped into a tikz text node."""
        tp = TitlePageBlock(
            book_title="B", page_role="title",
            inlines=[TextLineInline(spans=[StyledTextSpan(text="Cover")])],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.2, 0.3, 0.8, 0.5),
                page_or_screen_index=0,
            ),
        )
        code = CodeBlock(
            code_text="if x_1 > 0:\n    run()",
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.1, 0.6, 0.9, 0.8),
                page_or_screen_index=0,
            ),
        )
        c = ContainerUnit(title="ch", children=[tp, code])
        out = assemble_pages(_doc(c))
        assert "\\begin{verbatim}" in out
        assert "if x_1 > 0:" in out          # underscore not escaped
        assert "x\\_1" not in out

    def test_translation_used(self):
        p = _para("English text", page=0)
        p.metadata = {"translations": {"ru": {"target_text": "Русский текст"}}}
        c = ContainerUnit(title="ch", children=[p])
        doc = _doc(c)
        out = assemble_pages(doc, target_lang="ru")
        assert "Русский текст" in out
        assert "English text" not in out


class TestPositionalPageKeepsStructure:
    def test_container_heading_on_positional_page_survives(self):
        """Regression: nodes without a bbox were skipped on positional pages,
        so every \\chapter landing on a title/toc page was lost."""
        tp = TitlePageBlock(
            book_title="B", page_role="title",
            inlines=[TextLineInline(spans=[StyledTextSpan(text="Cover text")])],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.2, 0.3, 0.8, 0.5),
                page_or_screen_index=0,
            ),
        )
        c = ContainerUnit(title="Book Title", level=1, children=[tp])
        out = assemble_pages(_doc(c))
        assert "\\chapter{Book Title}" in out
        assert "Cover text" in out
        assert "tikzpicture" in out


class TestBlankPageKeepsContent:
    def test_blank_only_page_ships_even_without_a_link_destination(self):
        bp = BlankPageBlock(
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                page_or_screen_index=1,
            ),
        )
        c = ContainerUnit(children=[bp])
        out = assemble_pages(_doc(c))
        assert "\\thispagestyle{empty}\n\\null\n\\clearpage" in out

    def test_blank_page_with_other_content_does_not_discard_it(self):
        """Regression: role=blank emitted only \\clearpage, dropping every
        other block that shared the page — including container headings."""
        bp = BlankPageBlock(
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                page_or_screen_index=1,
            ),
        )
        c = ContainerUnit(title="Kept Heading", level=1,
                          children=[bp, _para("Kept text", page=1, y0=0.5, y1=0.6)])
        out = assemble_pages(_doc(c))
        assert "Kept text" in out
        assert "\\chapter{Kept Heading}" in out


class TestLayoutDecision:
    """The rule the editor consumes must match the one the PDF builder uses."""

    def test_positional_for_title_page(self):
        tp = TitlePageBlock(
            book_title="B", page_role="title",
            inlines=[TextLineInline(spans=[StyledTextSpan(text="Cover")])],
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.2, 0.3, 0.8, 0.5),
                page_or_screen_index=0,
            ),
        )
        c = ContainerUnit(children=[tp])
        pages = page_layout_map(_doc(c))
        assert pages[0]["layout"] == "positional"
        assert pages[0]["role"] == "title"

    def test_reflow_for_text_page(self):
        c = ContainerUnit(children=[_para("body", page=2)])
        pages = page_layout_map(_doc(c))
        assert pages[0]["layout"] == "reflow"

    def test_blank_only_page_is_blank(self):
        bp = BlankPageBlock(
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                page_or_screen_index=1,
            ),
        )
        c = ContainerUnit(children=[bp])
        pages = page_layout_map(_doc(c))
        assert pages[0]["layout"] == "blank"

    def test_blank_page_with_content_is_not_blank(self):
        bp = BlankPageBlock(
            visual_layout=VisualLayout(
                bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                page_or_screen_index=1,
            ),
        )
        c = ContainerUnit(children=[bp, _para("kept", page=1, y0=0.5, y1=0.6)])
        pages = page_layout_map(_doc(c))
        assert pages[0]["layout"] == "reflow"

    def test_map_reports_block_ids_and_pages_sorted(self):
        c = ContainerUnit(title="ch", children=[
            _para("p2", page=2), _para("p0", page=0),
        ])
        pages = page_layout_map(_doc(c))
        assert [p["page_index"] for p in pages] == [0, 2]
        assert all(p["block_ids"] for p in pages)


class TestTitlePageGeometry:
    """RFC 0021 §5.4: a merged title page keeps its sources' geometry."""

    def _title_doc(self):
        from src.analyzers.title_page import TitlePageAnalyzer
        from src.graph.knowledge_graph import KnowledgeGraph
        from src.graph.reading_graph import ReadingGraph

        lines = [
            _para("TRINITY COLLEGE", page=0, y0=0.20, y1=0.24),
            _para("COMPUTER LABORATORY", page=0, y0=0.26, y1=0.30),
            _para("ANNUAL REPORT 1979/80", page=0, y0=0.32, y1=0.36),
            _para("Copyright 1980, University Press Inc.", page=0, y0=0.80, y1=0.84),
        ]
        c = ContainerUnit(title="front", children=lines)
        doc = _doc(c)
        TitlePageAnalyzer().run(doc, ReadingGraph(), KnowledgeGraph())
        tp = next(
            ch for ch in c.children
            if isinstance(ch, TitlePageBlock) and not ch.is_tombstoned
        )
        return doc, tp

    def test_bbox_is_not_the_whole_page(self):
        _doc_, tp = self._title_doc()
        bb = tp.visual_layout.bounding_box
        assert (bb.x0, bb.y0, bb.x1, bb.y1) != (0.0, 0.0, 1.0, 1.0)
        assert bb.y0 == pytest.approx(0.20)
        assert bb.y1 == pytest.approx(0.84)

    def test_each_source_line_keeps_its_own_geometry(self):
        _doc_, tp = self._title_doc()
        boxes = [
            il.visual_layout.bounding_box
            for il in tp.inlines
            if getattr(il, "visual_layout", None)
        ]
        assert len(boxes) == 4
        assert [round(b.y0, 2) for b in boxes] == [0.20, 0.26, 0.32, 0.80]

    def test_sources_are_tombstoned_not_deleted(self):
        """RFC 0001 §2.4 — the originals stay reachable with their bbox."""
        doc, tp = self._title_doc()
        container = doc.root_containers[0]
        merged = [ch for ch in container.children if ch.is_tombstoned]
        assert len(merged) == 4
        assert all(ch.visual_layout.bounding_box for ch in merged)

    def test_title_page_renders_one_node_per_line(self):
        _doc_, tp = self._title_doc()
        slot = PageSlot(page_index=0, role="title", blocks=[tp])
        out = _render_positional(slot, "")
        assert out.count("\\node") == 4
        assert "TRINITY COLLEGE" in out
        assert "ANNUAL REPORT 1979/80" in out
