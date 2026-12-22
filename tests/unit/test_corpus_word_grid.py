import pymupdf as fitz

from src.corpus.word_grid import CorpusWordGrids
from src.krm.models import (ContainerUnit, KnowledgeDocument, NormalizedRect,
                            StyledTextSpan, TableBlock, TextLineInline, UnknownBlock, VisualLayout)


def test_short_words_become_rows_only_with_printed_separators(tmp_path, monkeypatch):
    rows = [["cat", "dog", "bat"], ["cot", "dig", "bit"], ["cut", "dug", "bet"]]

    def document(with_rules):
        with fitz.open() as source, fitz.open() as scan:
            page = source.new_page(width=300, height=300)
            if with_rules:
                for x in (95, 185):
                    page.draw_line((x, 85), (x, 150), color=(0, 0, 0), width=1)
            scan.new_page(width=300, height=300).insert_image(page.rect, pixmap=page.get_pixmap())
            path = tmp_path / f"scan-{with_rules}.pdf"
            scan.save(path)
        monkeypatch.setattr("src.corpus.word_grid.resolve_source_path", lambda _: str(path))
        # Some sources store the hidden text by column. The reading
        # exercise itself has three ruled rows.
        blocks = []
        for c in range(3):
            inlines = []
            for r in range(3):
                x, y = (.10 + c * .30, .30 + r * .055)
                layout = VisualLayout(NormalizedRect(x, y, x + .12, y + .045))
                inlines.append(TextLineInline(visual_layout=layout, spans=[StyledTextSpan(text=rows[r][c])]))
            blocks.append(UnknownBlock(inlines=inlines, visual_layout=inlines[0].visual_layout))
        root = ContainerUnit(children=blocks)
        CorpusWordGrids().run(KnowledgeDocument(root_containers=[root]), None, None)
        return root

    ruled = document(True)
    table, = [node for node in ruled.children if isinstance(node, TableBlock)]
    assert [[cell.content[0].inlines[0].spans[0].text for cell in row] for row in table.grid] == rows
    assert all(node.is_tombstoned for node in ruled.children if isinstance(node, UnknownBlock))
    unruled = document(False)
    assert all(isinstance(node, UnknownBlock) and not node.is_tombstoned for node in unruled.children)
