"""Recognize native PDF networks whose arrowed links connect drawn nodes."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
import unicodedata

import pymupdf as fitz

from src.adapters.pdf_glyphs import damaged_text
from src.corpus.pdf_layout import replace_pdf_lines
from src.krm.identity import derive_source_id
from src.krm.models import CodeBlock, DiagramBlock, NormalizedRect, VisualLayout
from src.krm.traversal import walk


_CAPTION = re.compile(r"^(?:Figure|Fig\.|Рис\.)\s+\d+(?:[.-]\d+)*\b", re.I)
_SUB_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


@dataclass(frozen=True)
class _Label:
    text: str
    box: fitz.Rect
    baseline: float
    size: float
    bold: bool = False


def _format_subscript(value):
    if re.fullmatch(r"[0-9]+", value):
        return value.translate(_SUB_DIGITS)
    value = value.replace("-", "−")
    return "_" + (value if len(value) == 1 else "{" + value + "}")


def _read_label(line):
    glyphs = [(glyph, span["size"]) for span in line["spans"] for glyph in span["chars"]]
    ink = [(glyph, size) for glyph, size in glyphs if glyph["c"].strip()]
    if not ink:
        return None
    first, size = ink[0]
    baseline = first["origin"][1]
    reading, shifted = "", ""
    previous = None
    for glyph, glyph_size in glyphs:
        char = glyph["c"]
        x, y = glyph["origin"]
        # PDF generators can keep the font size unchanged and shift each
        # glyph in a subscript within one text span.
        if (reading and previous and char.strip() and reading[-1:].strip()
                and .16 * size <= y - baseline <= .65 * size
                and x - previous["bbox"][2] <= .25 * size and glyph_size <= 1.1 * size):
            shifted += char
        else:
            if shifted:
                reading += _format_subscript(shifted)
                shifted = ""
            reading += char
        previous = glyph
    if shifted:
        reading += _format_subscript(shifted)
    reading = " ".join(reading.split()).replace("⨉", "×")
    if reading and not damaged_text(reading):
        bold = bool(line["spans"][0].get("flags", 0) & 16)
        return _Label(reading, fitz.Rect(line["bbox"]), baseline, size, bold)
    return None


def _attach_hats(labels):
    labels = list(labels)
    for index, hat in enumerate(labels):
        if hat.text != "^":
            continue
        targets = [i for i, label in enumerate(labels)
                   if label.text[:1].isalpha()
                   and abs(label.box.x0 - hat.box.x0) <= .23 * hat.size
                   and .15 * hat.size < label.baseline - hat.baseline < .7 * hat.size]
        if len(targets) == 1:
            target, = targets
            value = labels[target]
            text = unicodedata.normalize("NFC", value.text[0] + "\u0302" + value.text[1:])
            labels[target] = replace(value, text=text, box=value.box | hat.box)
            labels[index] = replace(hat, text="")
    return [label for label in labels if label.text]


def _retain_nested_subscripts(labels):
    symbols = {f"{base}{sub}": f"{base}_{sub}" for label in labels
               for base, sub in re.findall(r"(?<!\w)([a-z])_([a-z])(?!\w)", label.text)}

    def restore(match):
        return "_{" + symbols.get(match[1], match[1]) + "}"

    return [replace(label, text=re.sub(r"_\{([a-z]{2})\}", restore, label.text)) for label in labels]


def _wrapped_lane(labels, area):
    lane = sorted((label for label in labels if label.box.x0 <= area.x0 + .19 * area.width
                   and re.fullmatch(r"[A-Za-z][\w -]{3,}", label.text)), key=lambda label: label.baseline)
    groups = []
    for label in lane:
        if groups:
            last = groups[-1][-1]
            overlap = min(last.box.x1, label.box.x1) - max(last.box.x0, label.box.x0)
            if (.65 * last.size <= label.baseline - last.baseline <= 1.45 * last.size
                    and overlap >= .45 * min(last.box.width, label.box.width)
                    and not label.bold):
                groups[-1].append(label)
                continue
        groups.append([label])
    consumed = {id(label) for group in groups if len(group) > 1 for label in group}
    merged = []
    for group in groups:
        if len(group) == 1:
            continue
        first, *rest = group
        box = fitz.Rect(first.box)
        for label in rest:
            box |= label.box
        baseline = first.baseline if first.bold else sum(label.baseline for label in group) / len(group)
        separator = "   " if first.bold else " "
        merged.append(replace(first, box=box, baseline=baseline,
                              text=first.text + separator + " ".join(label.text for label in rest)))
    return [label for label in labels if id(label) not in consumed] + merged


def _vector_rails(area, drawings):
    """Narrow rounded frames can group the values of parallel vectors."""
    candidates = [path["rect"] for path in drawings if path["type"] in {"s", "fs"} and area.contains(path["rect"])
                  and 20 <= path["rect"].width <= .22 * area.width and 2.5 <= path["rect"].height <= 10
                  and sum(item[0] == "c" for item in path["items"]) >= 3]
    for rail in candidates:
        peers = sorted((other for other in candidates if abs(other.y0 - rail.y0) < 1
                        and abs(other.y1 - rail.y1) < 1), key=lambda other: other.x0)
        if len(peers) >= 3 and all(a.x1 + 3 < b.x0 for a, b in zip(peers, peers[1:])):
            return peers
    return []


def _rail_values(row, rails):
    if not rails or not (0 <= rails[0].y0 - row[0].baseline < 9 or 0 <= row[0].baseline - rails[0].y1 < 9):
        return None
    spans = [(rail.x0 + rail.x1) / 2 for rail in rails]
    groups = [[] for _ in rails]
    for label in row:
        center = (label.box.x0 + label.box.x1) / 2
        index = min(range(len(rails)), key=lambda i: abs(center - spans[i]))
        if not rails[index].x0 - 5 <= center <= rails[index].x1 + 5:
            return None
        groups[index].append(label.text)
    return "   |   ".join(" ".join(group) for group in groups) if all(groups) else None


def _render_row(row, text_rules):
    reading = row[0].text
    for first, second in zip(row, row[1:]):
        gap = second.box.x0 - first.box.x1
        ruled = (.76 <= first.size / second.size <= 1.28
                 and any(first.box.x1 < x < second.box.x0 and top < first.baseline - .5 * first.size
                         and bottom > first.baseline for x, top, bottom in text_rules))
        separator = " | " if ruled else "   " if gap > 1.85 * max(first.size, second.size) else " "
        reading += separator + second.text
    return reading


def _diagram_reading(labels, area=None, drawings=()):
    rails, text_rules = [], []
    if area is not None:
        labels = _wrapped_lane(labels, area)
        rails = _vector_rails(area, drawings)
        text_rules = [(a.x, min(a.y, b.y), max(a.y, b.y))
                      for path in drawings if path["type"] in {"s", "fs"} and (path.get("width") or 0) >= .9
                      for item in path["items"] if item[0] == "l"
                      for a, b in [item[1:]] if abs(a.x - b.x) < .25 and abs(a.y - b.y) >= 8]
    rows = []
    tolerance = .60 if area is not None else .43
    for label in sorted(labels, key=lambda label: label.baseline):
        if not rows or label.baseline - rows[-1][0].baseline > tolerance * min(label.size, rows[-1][0].size):
            rows.append([])
        rows[-1].append(label)
    rows = [sorted(row, key=lambda item: item.box.x0) for row in rows]
    if area is None:
        return "\n".join(" ".join(label.text for label in row) for row in rows)
    values = [_rail_values(row, rails) for row in rows]
    lines = [value or _render_row(row, text_rules) for value, row in zip(values, rows, strict=True)]
    for index, (row, following) in enumerate(zip(rows, rows[1:])):
        # A nearby bold name in the left margin introduces a vector band,
        # even when the indices sit a few points above its printed baseline.
        if (values[index] and row[0].baseline < rails[0].y0 and following[0].bold
                and following[0].box.x1 < rails[0].x0 and following[0].baseline - row[0].baseline < following[0].size):
            lines[index], lines[index + 1] = lines[index + 1], lines[index]
    return "\n".join(lines)


def _network(area, drawings):
    strokes, heads, nodes = [], [], set()
    for drawing in drawings:
        if drawing["type"] not in {"s", "f", "fs"} or not area.contains(drawing["rect"]):
            continue
        box = drawing["rect"]
        items = drawing["items"]
        if 4 <= box.width <= 26 and 4 <= box.height <= 26 and all(item[0] == "c" for item in items) and len(items) == 4:
            nodes.add(tuple(round(v, 1) for v in box))
        if drawing["type"] in {"f", "fs"} and .6 <= box.width <= 9 and .6 <= box.height <= 9:
            if len(items) in {2, 3} and all(item[0] == "l" for item in items):
                heads.append(box + (-.7, -.7, .7, .7))
        if drawing["type"] not in {"s", "fs"} or len(items) != 1 or items[0][0] != "l":
            continue
        _, a, b = items[0]
        if abs(a.y - b.y) >= 8 and abs(a.x - b.x) >= 3 and abs(a - b) >= 14:
            strokes.append((a, b))
    connected = {tuple(round(v, 1) for point in (a, b) for v in point) for a, b in strokes
                 if any(head.contains(a) or head.contains(b) for head in heads)}
    return len(nodes) >= 3 and len(connected) >= 6


def _normalized(box, page):
    return NormalizedRect(*(max(0.0, min(1.0, v / n))
                            for v, n in zip(box, (page.rect.width, page.rect.height) * 2, strict=True)))


def _native_labels(page, clip=None):
    return [label for block in page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE, clip=clip)["blocks"]
            for line in block.get("lines", ()) if line["dir"][0] > .99 and (label := _read_label(line))]


def _labels_in_rect(labels, rect):
    return _attach_hats([label for label in labels if rect.y0 <= label.baseline < rect.y1
                         and rect.x0 - 1 <= (label.box.x0 + label.box.x1) / 2 < rect.x1 + 1])


def _label_geometry(labels, page):
    return [dict(text=label.text, **vars(_normalized(label.box, page))) for label in labels]


def restore_native_diagrams(doc, page, source_uri):
    if not any(_CAPTION.match("".join(span.text for span in inline.spans).strip())
               for block in doc.root_containers[0].children for inline in getattr(block, "inlines", ())):
        return
    drawings = page.get_drawings(extended=True)
    frames = {tuple(bounds) for path in drawings
              if path["type"] in {"group", "clip"} and (bounds := path.get("scissor", path.get("rect")))
              and .2 * page.rect.width <= bounds.width <= .92 * page.rect.width
              and .09 * page.rect.height <= bounds.height <= .7 * page.rect.height}
    if not frames:
        return
    labels = _native_labels(page)
    captions = [label for label in labels if _CAPTION.match(label.text)]
    root = doc.root_containers[0]
    accepted = []
    for rect in sorted(map(fitz.Rect, frames), key=lambda box: (-box.get_area(), box.y0, box.x0)):
        if any(other.contains(rect) for other in accepted):
            continue
        caption = next((label for label in captions
                        if 0 < label.baseline - rect.y1 < 2.4 * label.size
                        and rect.x0 - .16 * rect.width <= label.box.x0 <= rect.x1), None)
        if caption is None or not _network(rect, drawings):
            continue
        labels_inside = _retain_nested_subscripts(_labels_in_rect(labels, rect))
        if len(labels_inside) < 8:
            continue
        bounds = _normalized(rect, page)
        diagram = DiagramBlock(
            id=derive_source_id("native-diagram", source_uri, 0, bounds, caption.text),
            caption_text=caption.text,
            labels=_label_geometry(labels_inside, page),
            visual_layout=VisualLayout(bounds), parent_container_id=root.id,
            metadata={"extraction_method": "pdf_vector_diagram",
                      "diagram_label_text": _diagram_reading(labels_inside, rect, drawings)},
        )

        def inside(box):
            return (bounds.x0 <= (box.x0 + box.x1) / 2 < bounds.x1
                    and bounds.y0 <= (box.y0 + box.y1) / 2 < bounds.y1)

        def code_label(node):
            return isinstance(node, CodeBlock) and node.visual_layout is not None and inside(node.visual_layout.bounding_box)

        replace_pdf_lines(root, inside, diagram, take_block=code_label)
        accepted.append(rect)


def retain_native_diagram_labels(doc, page):
    """Capture native glyphs in diagrams already located by the ink detector."""
    diagrams = [node for node in walk(doc) if isinstance(node, DiagramBlock) and not node.is_tombstoned
                and node.visual_layout and node.visual_layout.bounding_box
                and not (node.metadata or {}).get("diagram_label_text")
                and (node.metadata or {}).get("printed_ink")]
    for diagram in diagrams:
        bounds = diagram.visual_layout.bounding_box
        width, height = page.rect.width, page.rect.height
        rect = fitz.Rect(bounds.x0 * width, bounds.y0 * height, bounds.x1 * width, bounds.y1 * height)
        labels = _labels_in_rect(_native_labels(page, rect), rect)
        if len(labels) >= 3:
            diagram.labels = _label_geometry(labels, page)
            diagram.metadata["diagram_label_text"] = _diagram_reading(labels)
