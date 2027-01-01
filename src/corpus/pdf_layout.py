"""Keep source geometry when replacing positioned PDF text with a structural unit."""

from src.krm.models import NormalizedRect, ParagraphBlock, UnknownBlock


def replace_pdf_lines(root, belongs, replacement):
    children = []
    inserted = False
    for node in root.children:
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
