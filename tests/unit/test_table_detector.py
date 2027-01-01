"""TableDetector must not tombstone blocks it does not absorb."""


def test_ruled_bands_use_first_positioned_cell_and_keep_unplaced_rows():
    import pymupdf

    from src.analyzers.table.rules import _make_cell, _regrid_ruled_bands
    from src.krm.models import NormalizedRect, TableBlock, TableCell, VisualLayout

    placeholder = TableCell()
    positioned = [placeholder, _make_cell("Heading", NormalizedRect(.16, .20, .35, .30), None, 0)]
    table = TableBlock(grid=[positioned], visual_layout=VisualLayout(NormalizedRect(.1, .1, .9, .8)),
                       metadata={"column_rule_x": [.5], "rule_y": [.15, .45, .8]})
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=300)
        page.insert_text((48, 85), "Heading")
        _regrid_ruled_bands(page, table)
        assert table.grid == [positioned]
        table.grid.append([TableCell()])
        _regrid_ruled_bands(page, table)
        assert len(table.grid) == 2


def test_scan_words_separate_values_crossing_a_printed_rule():
    import pymupdf

    from src.analyzers.table.rules import _cell_text_of, _make_cell, _split_cells_at_rules
    from src.krm.models import NormalizedRect, TableBlock, VisualLayout

    joined = _make_cell("7,5 | 6,1", NormalizedRect(.2, .3, .8, .4), None, 0)
    header = _make_cell("Minimum depth", NormalizedRect(.3, .16, .7, .23), None, 0)
    table = TableBlock(grid=[[header], [joined]], row_count=2, column_count=1,
                       visual_layout=VisualLayout(NormalizedRect(.15, .1, .85, .5)), metadata={"column_rule_x": [.5]})
    words = [(0.2, .3, .28, .4, "7,5", 0, 0, 0), (.49, .3, .51, .4, "|", 0, 0, 1),
             (.72, .3, .8, .4, "6,1", 0, 0, 2),
             (.30, .16, .46, .23, "Minimum", 1, 0, 0), (.55, .16, .70, .23, "depth", 1, 0, 1)]
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=200)
        page.draw_line((150, 58), (150, 90), width=1)
        _split_cells_at_rules(page, table, words)
    assert [_cell_text_of(cell) for cell in table.grid[0]] == ["Minimum depth"]
    assert [_cell_text_of(cell) for cell in table.grid[1]] == ["7,5", "6,1"]
    assert table.column_count == 2
class TestRejectedRunKeepsBlocks:
    """RFC 0001 §2.4: tombstoning is for content absorbed elsewhere.

    A run that fails validation has nothing to absorb it, so its blocks must
    stay alive — they were being marked before the checks ran and vanished.
    """

    def _doc(self, texts, y0=0.60, step=0.03):
        from src.krm.models import (
            ContainerUnit, KnowledgeDocument, NormalizedRect,
            ParagraphBlock, StyledTextSpan, TextLineInline, VisualLayout,
        )
        kids = []
        for i, t in enumerate(texts):
            y = y0 + i * step
            kids.append(ParagraphBlock(
                inlines=[TextLineInline(spans=[StyledTextSpan(text=t)])],
                visual_layout=VisualLayout(
                    bounding_box=NormalizedRect(0.09, y, 0.45, y + 0.02),
                    page_or_screen_index=1,
                ),
            ))
        c = ContainerUnit(title="ch", children=kids)
        return KnowledgeDocument(title="T", root_containers=[c]), c

    def _run(self, doc):
        from src.analyzers.table import TableDetectorAnalyzer
        from src.graph.knowledge_graph import KnowledgeGraph
        from src.graph.reading_graph import ReadingGraph
        TableDetectorAnalyzer().run(doc, ReadingGraph(), KnowledgeGraph())

    def test_appendix_list_survives(self):
        """The real case: four TOC appendix lines were silently deleted."""
        doc, c = self._doc([
            "Appendix A  Equipment", "Appendix B  Staff",
            "Appendix C  Costs", "Appendix D  Glossary",
        ])
        self._run(doc)
        alive = [ch for ch in c.children if not ch.is_tombstoned]
        assert len(alive) == 4, "rejected run tombstoned its blocks anyway"
        assert not any(type(ch).__name__ == "TableBlock" for ch in c.children)

    def test_no_block_is_tombstoned_without_a_table(self):
        doc, c = self._doc(["A  1", "B  2", "C  3", "D  4"])
        self._run(doc)
        tombstoned = [ch for ch in c.children if ch.is_tombstoned]
        tables = [ch for ch in c.children if type(ch).__name__ == "TableBlock"]
        assert not tombstoned or tables, "content tombstoned with nothing to absorb it"

    def test_real_table_still_detected(self):
        """The guard must not disarm detection of genuine tables."""
        doc, c = self._doc([
            "Year   Count   Total", "1979   12      144", "1980   15      225",
            "1981   18      324", "1982   21      441", "1983   24      576",
        ])
        self._run(doc)
        tables = [ch for ch in c.children if type(ch).__name__ == "TableBlock"]
        assert len(tables) == 1
        assert any(ch.is_tombstoned for ch in c.children)

    def test_short_printed_sentences_are_not_a_single_column_table(self):
        doc, c = self._doc([
            "The spring is warm.", "We walked to the river.", "The trees were green.",
            "I saw two birds.", "Then we went home.",
        ])
        self._run(doc)
        assert len(c.children) == 5
        assert all(type(ch).__name__ == "ParagraphBlock" and not ch.is_tombstoned for ch in c.children)

    def test_detached_number_aligned_with_a_formula_cannot_make_a_prose_table(self):
        from src.krm.models import FormulaBlock, NormalizedRect, TableBlock, VisualLayout

        texts = ["Choose a value from the interval", "(7.4)", "Repeat the construction on the left",
                 "to obtain an equivalent expression", "A comparison of the two procedures"]
        for has_formula in (False, True):
            doc, container = self._doc(texts)
            label = container.children[1]
            label.visual_layout.bounding_box = NormalizedRect(.40, .63, .45, .65)
            if has_formula:
                formula = FormulaBlock(latex_expression="a + b = c",
                                       visual_layout=VisualLayout(NormalizedRect(.20, .63, .32, .65),
                                                                  page_or_screen_index=1))
                container.children.insert(1, formula)
            self._run(doc)
            assert any(isinstance(node, TableBlock) for node in container.children) is not has_formula
            if has_formula:
                assert not label.is_tombstoned and not formula.is_tombstoned

    def test_sentence_wrapping_does_not_make_a_one_column_table(self):
        doc, c = self._doc([
            "The price changes when the tailor",
            "buys a different length of cloth",
            "of the same kind, as the two",
            "quantities are proportional.",
            "The resulting value can be calculated",
            "from the known price of one unit",
        ])
        self._run(doc)
        assert len(c.children) == 6
        assert all(type(ch).__name__ == "ParagraphBlock" and not ch.is_tombstoned for ch in c.children)

    def test_wrapped_paragraph_above_written_addition_is_not_a_table(self):
        doc, c = self._doc([
            "We can add these numbers by",
            "writing them one below the other",
            "and keeping digits with the same",
            "place value in the same column",
            "as shown:",
            "3,028 3,0280",
            "+ 0,61 + 0,6100",
            "12,1402 12,1402",
            "---------------",
            "15,7782 15,7782",
        ])
        self._run(doc)
        assert all(type(ch).__name__ == "ParagraphBlock" and not ch.is_tombstoned for ch in c.children)

    def test_index_column_on_a_spread_is_not_a_one_column_table(self):
        doc, c = self._doc([
            "Absolute measurement 101", "Adding two variables 45", "Binary division method 25",
            "Circular shift register 27", "Common logarithm 151", "Decimal conversion 40",
        ])
        c.metadata = {"ocr_spread_flow": True}
        self._run(doc)
        assert not any(type(ch).__name__ == "TableBlock" or ch.is_tombstoned for ch in c.children)

    def test_repeated_columns_reject_unaligned_formula_fragments(self):
        from src.analyzers.table.analyzer import _repeated_columns
        from src.krm.models import NormalizedRect, TableCell, VisualLayout

        def row(y, second):
            return [TableCell(visual_layout=VisualLayout(NormalizedRect(x, y, x + .02, y + .02)))
                    for x in (.1, second)]

        assert _repeated_columns([row(.1, .36), row(.2, .362), row(.3, .359)])
        assert not _repeated_columns([row(.1, .26), row(.2, .42), row(.3, .59)])

    def test_fragmented_ocr_on_a_spread_needs_repeated_table_columns(self):
        from src.analyzers.table.rules import _table_from_lines
        from src.krm.models import (
            ContainerUnit, KnowledgeDocument, NormalizedRect,
            ParagraphBlock, StyledTextSpan, TableBlock, TextLineInline, VisualLayout,
        )

        def build(offsets):
            inlines = []
            for i, offset in enumerate(offsets):
                y = .25 + i * .03
                for x, text in ((.54, f"Group {i + 1}"), (offset, f"{12 + i} kg")):
                    inlines.append(TextLineInline(spans=[StyledTextSpan(text=text)],
                                                  visual_layout=VisualLayout(NormalizedRect(x, y, x + .06, y + .015))))
            block = ParagraphBlock(inlines=inlines, visual_layout=VisualLayout(NormalizedRect(.54, .25, .97, .38)))
            assert _table_from_lines(block) is not None
            flow = ContainerUnit(children=[block], metadata={"ocr_spread_flow": True})
            self._run(KnowledgeDocument(root_containers=[flow]))
            return block, flow.children

        prose, children = build([.64, .72, .81, .90])
        assert children == [prose] and not prose.is_tombstoned
        rows, tables = build([.80, .801, .797, .80])
        assert rows not in tables and len(tables) == 1 and isinstance(tables[0], TableBlock)
        assert (tables[0].row_count, tables[0].column_count) == (4, 2)


    def test_long_single_lines_one_under_another_are_no_table(self):
        """The Intel 3000 manual's logic equations, a line to a block, each
        running the width of the page: lines of display formulas, not the
        rows of a table of one column."""
        doc, c = self._doc([
            "Cn + 7 = Y6X6 + Y6Y5X5 + Y6Y5Y4X4 + Y6Y5Y4Y3X3 + Y6Y5Y4Y3Y2X2 + Y6Y5Y4Y3Y2Y1X1",
            "Cn + 8 = High Impedance State when ECn + 8 Low and the carry is not driven",
            "Cn + 8 = Y7X7 + Y7Y6X6 + Y7Y6Y5X5 + Y7Y6Y5Y4X4 + Y7Y6Y5Y4Y3X3 + Y7Y6Y5Y4Y3Y2X2",
            "Cn + 9 = Y8X8 + Y8Y7X7 + Y8Y7Y6X6 + Y8Y7Y6Y5X5 + Y8Y7Y6Y5Y4X4 + Y8Y7Y6Y5Y4Y3X3",
            "Cn + 10 = Y9X9 + Y9Y8X8 + Y9Y8Y7X7 + Y9Y8Y7Y6X6 + Y9Y8Y7Y6Y5X5 + Y9Y8Y7Y6Y5Y4X4",
        ])
        self._run(doc)
        assert not any(type(ch).__name__ == "TableBlock" for ch in c.children)
        assert not any(ch.is_tombstoned for ch in c.children)
