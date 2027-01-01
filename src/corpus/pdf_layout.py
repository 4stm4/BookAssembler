"""Keep source geometry when replacing positioned PDF text with a structural unit."""

import re

from src.krm.models import NormalizedRect, ParagraphBlock, UnknownBlock


_WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
_WRAP = re.compile(r"(?<![\w-])([A-Za-z]{2,})([-\u00ad])[ \t]*\n[ \t]*([a-z]{2,})(?![\w-])")


def native_pdf_spellings(readings):
    return {match[0].casefold() for text in readings for match in _WORD.finditer(text)}


def join_native_pdf_wraps(text, spellings):
    """Use independently printed spellings to resolve hyphens at physical line ends."""
    def join(match):
        first, hyphen, second = match.groups()
        solid, literal = first + second, f"{first}-{second}"
        if hyphen == "\u00ad":
            return solid
        if literal.casefold() in spellings:
            return literal
        return solid if solid.casefold() in spellings else match[0]

    return _WRAP.sub(join, text)


def replace_pdf_lines(root, belongs, replacement, *, take_block=None):
    children = []
    inserted = False
    for node in root.children:
        if take_block and take_block(node):
            if not inserted:
                children.append(replacement)
                inserted = True
            continue
        if isinstance(node, (UnknownBlock, ParagraphBlock)):
            kept = [line for line in node.inlines if not line.visual_layout
                    or not line.visual_layout.bounding_box or not belongs(line.visual_layout.bounding_box)]
            if len(kept) != len(node.inlines):
                if not inserted:
                    children.append(replacement)
                    inserted = True
                if not kept:
                    continue
                node.inlines = kept
                boxes = [line.visual_layout.bounding_box for line in kept
                         if line.visual_layout and line.visual_layout.bounding_box]
                if node.visual_layout and boxes:
                    node.visual_layout.bounding_box = NormalizedRect(min(box.x0 for box in boxes),
                                                                     min(box.y0 for box in boxes),
                                                                     max(box.x1 for box in boxes),
                                                                     max(box.y1 for box in boxes))
        children.append(node)
    if inserted:
        root.children = children
