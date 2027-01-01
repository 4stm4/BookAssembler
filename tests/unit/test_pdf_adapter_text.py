"""The PDF adapter converts text; it does not judge it (RFC 0008 §5.2).

Two ways it used to lose text, both measured on the TOC test books:
  * spaces that the PDF wrote as spans of their own were skipped, gluing
    "Command Line Editing" into "CommandLineEditing" (readline, MetaPost);
  * a "garbage" check dropped blocks outright — every dotted-leader contents
    line and every Cyrillic paragraph without a Latin word went with it.
"""
import io
from types import SimpleNamespace

import pytest

from src.adapters.pdf_adapter import PdfSourceAdapter
from src.adapters import pdf_glyphs
from src.adapters.pdf_bitmap_glyphs import BitmapText, Glyph, _digit, _is_double_struck_one, _number_span
from src.krm.identity import derive_source_id


def _pdf(draw) -> bytes:
    fitz = pytest.importorskip("pymupdf")
    doc = fitz.open()
    draw(doc.new_page())
    data = doc.tobytes()
    doc.close()
    return data


def _texts(raw: bytes):
    doc = PdfSourceAdapter().parse(io.BytesIO(raw), "file://t.pdf")
    return [
        " ".join(s.text for i in (b.inlines or []) for s in i.spans).strip()
        for b in doc.root_containers[0].children
        if getattr(b, "inlines", None)
    ]


def test_native_math_reads_lowered_glyphs_and_compact_set_operators():
    def span(text, y, size, font):
        return {"text": text, "size": size, "font": font, "origin": (10, y)}

    line = {"spans": [span("q", 20, 10, "CMMI10"), span("7", 22, 7, "CMR7")]}
    assert pdf_glyphs.native_math_line(line) == ("q_7", "q₇")
    line = {"spans": [span("T = V ∩B", 20, 9, "CMSY9")]}
    assert pdf_glyphs.native_math_line(line) == ("T = V∩B", "T = V∩B")
    line = {"spans": [span("K(a;[TAG];b)", 20, 9, "Times")]}
    assert pdf_glyphs.native_math_line(line) == ("K(a; [TAG]; b)", "K(a; [TAG]; b)")
    assert pdf_glyphs.native_math_line({"spans": [span("Standard text with V ∩ B", 20, 9, "CMR9")]}) is None


def test_native_pdf_excludes_transparent_microtext_but_retains_visible_neighbors():
    fitz = pytest.importorskip("pymupdf")

    def draw(page):
        page.insert_text((30, 60), "Visible text", fontsize=10)
        page.insert_text((58, 60), "invisible anchor", fontsize=.3, fill_opacity=0)
        page.insert_text((30, 79), "Tiny print", fontsize=.7)

    doc = PdfSourceAdapter().parse(io.BytesIO(_pdf(draw)), "file://t.pdf", {"recover_pdf_glyphs": True})
    reading = " ".join(s.text for block in doc.root_containers[0].children
                       for inline in getattr(block, "inlines", []) for s in inline.spans)
    assert "Visible text" in reading and "Tiny print" in reading
    assert "invisible anchor" not in reading


def test_spaces_written_as_their_own_spans_are_kept():
    """One span per word, the space between in a different font — so the
    space is a span of its own, as TeX output often has it."""
    fitz = pytest.importorskip("pymupdf")

    def draw(page):
        x = 72
        for word, font in (("Command", "helv"), (" ", "tiro"), ("Line", "helv"),
                           (" ", "tiro"), ("Editing", "helv")):
            page.insert_text((x, 100), word, fontname=font, fontsize=11)
            x += fitz.get_text_length(word, fontname=font, fontsize=11)
    texts = _texts(_pdf(draw))
    assert any("Command Line Editing" in t for t in texts), texts


def test_dotted_leader_line_survives():
    def draw(page):
        page.insert_text((72, 100), "2.1 Mandatory packages " + "." * 60 + " 3")
    texts = _texts(_pdf(draw))
    assert any("Mandatory packages" in t for t in texts), texts


def test_debris_is_emitted_for_an_analyzer_to_judge():
    """Dropping it here left no trace; ScanNoiseAnalyzer tombstones it."""
    def draw(page):
        page.insert_text((72, 100), ", 1IIIIiK,8I ,..i!C\"'-")
    texts = _texts(_pdf(draw))
    assert any("IIIIiK" in t for t in texts), texts


def test_id_ordinals_use_the_same_precision_as_source_identity(monkeypatch):
    fitz = pytest.importorskip("pymupdf")
    raw = _pdf(lambda page: None)

    def overlapping_blocks(page, mode, **kwargs):
        def block(dx):
            box = tuple(size * position for size, position in zip(
                (page.rect.width, page.rect.height) * 2, (.125 + dx, .2, .250 + dx, .3), strict=True))
            return {"type": 0, "bbox": box, "lines": [{"bbox": box, "spans": [
                {"bbox": box, "text": "0", "font": "Courier", "size": 12},
            ]}]}

        return {"blocks": [block(0), block(0.0000001)]}

    monkeypatch.setattr(fitz.Page, "get_text", overlapping_blocks)
    source = "file://near-overlap.pdf"
    doc = PdfSourceAdapter().parse(io.BytesIO(raw), source)
    first, second = doc.root_containers[0].children
    bounds = first.visual_layout.bounding_box
    assert bounds != second.visual_layout.bounding_box
    assert first.id == derive_source_id("code", source, 0, bounds, "0")
    assert second.id == derive_source_id("code", source, 0, bounds, "0", ordinal=1)


def test_named_math_glyph_is_recovered_at_its_own_position(monkeypatch):
    class Page:
        parent = SimpleNamespace(extract_font=lambda _xref: ("CMEX10", "cff", "Type1", b"font"))

        def get_fonts(self, *, full):
            return [(11, "cff", "Type1", "ABCDEF+CMEX10")]

        def get_texttrace(self):
            return [{"font": "CMEX10", "chars": [(0xfffd, 1, (10, 20), ()), (0xfffd, 0, (11, 20), ())]}]

        def get_text(self, mode, *, flags):
            font = {"font": "CMEX10"}
            if mode == "dict":
                font["text"] = "\ufffd\ufffd"
            else:
                font["chars"] = [{"origin": (x, 20), "c": "\ufffd"} for x in (10, 11)]
            return {"blocks": [{"lines": [{"spans": [font]}]}]}

    monkeypatch.setattr(pdf_glyphs.fitz, "Font", lambda **_: SimpleNamespace(glyph_count=2, this=None))
    monkeypatch.setattr(pdf_glyphs.fitz.mupdf, "fz_get_glyph_name2", lambda _font, _glyph: "summationdisplay")
    assert pdf_glyphs.text_blocks(Page(), 0)[0]["lines"][0]["spans"][0]["text"] == "∑\ufffd"


def test_same_named_math_fonts_must_agree_on_the_glyph_at_that_index(monkeypatch):
    origin = (10, 30)
    page = SimpleNamespace(
        parent=SimpleNamespace(extract_font=lambda xref: ("CMEX10", "pfa", "Type1", bytes([xref]))),
        get_fonts=lambda **_: [(11, "pfa", "Type1", "AAAAAA+CMEX10"), (12, "pfa", "Type1", "BBBBBB+CMEX10")],
        get_texttrace=lambda: [{"font": "CMEX10", "size": 10, "chars": [(0xfffd, 1, origin, ())]}],
    )
    monkeypatch.setattr(pdf_glyphs.fitz, "Font", lambda fontbuffer: SimpleNamespace(glyph_count=2, this=fontbuffer[0]))
    names = {11: "summationdisplay", 12: "summationtext"}
    monkeypatch.setattr(pdf_glyphs.fitz.mupdf, "fz_get_glyph_name2", lambda font, _: names[font])
    assert pdf_glyphs._recover_names(page) == {("CMEX10", origin, "\ufffd"): ("summation", 10)}

    names[12] = "productdisplay"
    assert pdf_glyphs._recover_names(page) == {}


@pytest.mark.parametrize(("order", "brace"), [("LUVR", "⏞"), ("VRLU", "⏟")])
def test_complete_math_glyphs_merge_without_consuming_adjacent_text(order, brace):
    lines, names = [], {}

    def append(x, y, name, text="\ufffd", font="CMEX10"):
        box = (x, y, x + 4.5, y + 5)
        origin = (x, y)
        span = {"font": font, "bbox": box, "chars": [{"c": text, "origin": origin, "bbox": box}]}
        lines.append({"bbox": box, "spans": [span]})
        if name:
            names[font, origin, text] = name, 10

    for y, name in zip((10, 16, 22, 28), ("radicaltp", "radicalvertex", "radicalvertex", "radicalbt"), strict=True):
        append(10, y, name)
    append(4, 19, None, "3", "CMR10")
    parts = {direction: name for name, direction in pdf_glyphs._BRACE_PARTS.items()}
    for x, y, name in zip((30, 40, 44.5, 54.5), (50.00006, 50, 50, 50), map(parts.__getitem__, order), strict=True):
        append(x, y, name)
    append(36, 45, None, "label", "CMR10")
    append(70, 56, "radicaltp")
    append(70, 62, "radicalvertex")

    result, = pdf_glyphs._apply_math_names([{"bbox": (0, 10, 75, 67), "lines": lines}], names)
    spans = [span for line in result["lines"] for span in line["spans"]]
    assert [span["text"] for span in spans] == ["√", "3", brace, "label", "\ufffd", "\ufffd"]
    assert spans[0]["bbox"] == (10, 10, 14.5, 33)
    assert spans[2]["bbox"] == pytest.approx((30, 50, 59, 55.00006))


def test_zero_advance_type3_masks_do_not_replace_native_text():
    class Page:
        def __init__(self):
            self.parent = self

        def get_fonts(self, *, full):
            return [(3, "n/a", "Type3", "Mask"), (4, "n/a", "Type3", "BitmapText")]

        def xref_get_key(self, xref, key):
            if key in {"ToUnicode", "FontMatrix"}:
                return "null", "null"
            assert key == "CharProcs"
            return "dict", "<</a0 6 0 R/a1 7 0 R/a2 8 0 R>>" if xref == 3 else "<</a0 6 0 R/a1 9 0 R>>"

        def xref_stream(self, xref):
            if xref == 8:
                return b"3 0 0 0 0 0 d1\n"
            width = b"3" if xref == 9 else b"0"
            return width + b" 0 0 0 3 4 d1\n3 0 0 4 0 0 cm\nBI\n/IM true\n/BPC 1\nID \x00\nEI\n"

        def get_text(self, mode, *, flags):
            mask = {"font": "Mask", "text": "\ufffd", "bbox": (10, 20, 18, 30)}
            label = {"font": "BitmapText", "text": "01", "bbox": (22, 20, 31, 30)}
            mixed = {"bbox": (10, 20, 31, 30), "spans": [mask, label]}
            mask_only = {"bbox": mask["bbox"], "spans": [mask]}
            return {"blocks": [{"type": 0, "bbox": mixed["bbox"], "lines": [mask_only, mixed]}]}

    page = Page()
    assert pdf_glyphs.drawing_fonts(page) == {"Mask"}
    block, = pdf_glyphs.text_blocks(page, 0)
    line, = block["lines"]
    assert [span["text"] for span in line["spans"]] == ["01"]
    assert block["bbox"] == line["bbox"] == (22, 20, 31, 30)


def test_bitmap_marker_requires_two_stems_and_a_native_bracket():
    import numpy as np

    ink = np.zeros((60, 42), dtype=bool)
    ink[8:58, 13:18] = True
    ink[:58, 25:30] = True
    ink[10:14, :25] = True
    ink[-3:, :] = True
    assert _is_double_struck_one(ink)
    ink[16:50, 13:18] = False
    assert not _is_double_struck_one(ink)

    origin = (10, 30)
    raw = {"c": "\x0e", "origin": origin, "bbox": (10, 30, 10, 30)}
    marker = {"font": "Mask", "chars": [raw]}
    literal = {"font": "Text", "chars": [{"c": "[", "origin": (15, 36)}]}
    matched = {"spans": [marker, literal]}
    unmatched = {"spans": [marker]}
    recovered = BitmapText({("Mask", origin): Glyph("𝟙", (10, 30, 14.3, 36))}, [])
    recovered.apply([{"lines": [matched, unmatched]}])
    assert matched["spans"][0]["chars"][0]["c"] == "𝟙"
    assert matched["spans"][0]["bbox"] == (10, 30, 14.3, 36)
    assert unmatched["spans"][0]["chars"] == [raw]


def test_bitmap_tick_label_preserves_its_decimal_and_rejects_partial_groups():
    import numpy as np

    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        page = doc.new_page(width=100, height=100)
        page.insert_text((10, 80), "5", fontname="helv", fontsize=60)
        pix = page.get_pixmap(colorspace=fitz.csGRAY)
        assert _digit(np.frombuffer(pix.samples, np.uint8).reshape(100, 100) < 128) == "5"

    zero = Glyph("0", (10, 20, 13.3, 25.3))
    dot = Glyph(".", (14, 24.5, 15, 25.2))
    five = Glyph("5", (16, 20, 19.3, 25.3))
    label = _number_span([zero, dot, five], "Mask")
    assert "".join(char["c"] for char in label["chars"]) == "0.5"
    assert label["bbox"] == (10, 20, 19.3, 25.3)
    minus = Glyph("-", (7, 22.5, 9, 23.3))
    negative = _number_span([minus, five], "Mask")
    assert negative is None  # This digit is too far from the minus.
    negative = _number_span([minus, zero, dot, five], "Mask")
    assert "".join(char["c"] for char in negative["chars"]) == "-0.5"
    assert _number_span([zero, dot, None], "Mask") is None
    assert _number_span([zero, dot, Glyph("5", (16, 29, 19.3, 34.3))], "Mask") is None


def test_tex_picture_font_spans_do_not_consume_their_labels(monkeypatch):
    class Page:
        def __init__(self):
            self.parent = self

        def get_fonts(self, *, full):
            return [(6, "cff", "Type1", "ABCDEF+LINE10"), (7, "cff", "Type1", "LINEW10"),
                    (8, "cff", "Type1", "LCIRCLE10"), (9, "cff", "Type1", "CMR10")]

        def xref_get_key(self, xref, key):
            assert key == "ToUnicode"
            return ("xref", "10 0 R") if xref == 8 else ("null", "null")

        def extract_font(self, xref):
            return "", "cff", "Type1", xref

        def get_text(self, mode, *, flags):
            spans = [
                {"font": "LINE10", "text": "\x01\ufffd", "bbox": (10, 20, 18, 30)},
                {"font": "CMR10", "text": "0", "bbox": (22, 20, 31, 30)},
                {"font": "LINEW10", "text": "A", "bbox": (35, 20, 44, 30)},
                {"font": "LCIRCLE10", "text": "B", "bbox": (49, 20, 58, 30)},
            ]
            line = {"bbox": (10, 20, 58, 30), "spans": spans}
            return {"blocks": [{"type": 0, "bbox": line["bbox"], "lines": [line]}]}

    monkeypatch.setattr(pdf_glyphs.fitz, "Font", lambda fontbuffer: SimpleNamespace(glyph_count=2, this=fontbuffer))
    monkeypatch.setattr(pdf_glyphs.fitz.mupdf, "fz_get_glyph_name2", lambda font, gid: "a14" if font == 6 else "A")
    page = Page()
    assert pdf_glyphs.drawing_fonts(page) == {"LINE10"}
    block, = pdf_glyphs.text_blocks(page, 0)
    line, = block["lines"]
    assert [span["text"] for span in line["spans"]] == ["0", "A", "B"]
    assert block["bbox"] == line["bbox"] == (22, 20, 58, 30)
