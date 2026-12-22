"""TableDetector must not tombstone blocks it does not absorb."""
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
