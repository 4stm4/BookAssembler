"""Recover the printed geometry and labels of a two-sided IC pinout."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import logging
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

log = logging.getLogger(__name__)


def is_pinout_caption(caption):
    return bool(re.search(r"\bpin[ -]?out\b|распиновк", caption, re.I))


def _strokes(ink, length, horizontal):
    shape = (1, length) if horizontal else (length, 1)
    gaps = (1, 5) if horizontal else (5, 1)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones(gaps, np.uint8))
    lines = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
    _, _, boxes, _ = cv2.connectedComponentsWithStats(lines)
    return [(int(x), int(y), int(x+w), int(y+h)) for x, y, w, h, _ in boxes[1:]]


def _package(ink):
    height, width = ink.shape
    sides = [b for b in _strokes(ink, max(10, int(height*.34)), False) if b[2]-b[0] < width*.025]
    ends = [b for b in _strokes(ink, max(10, int(width*.19)), True) if b[3]-b[1] < height*.03]
    candidates = []
    for left in sides:
        for right in sides:
            x0, x1 = (left[0]+left[2])//2, (right[0]+right[2])//2
            if not width*.15 < x1-x0 < width*.75:
                continue
            margin = width*.025
            spanning = [e for e in ends if abs(e[0]-x0) < margin and abs(e[2]-x1) < margin]
            if len(spanning) < 2:
                continue
            y0 = min((e[1]+e[3])//2 for e in spanning)
            y1 = max((e[1]+e[3])//2 for e in spanning)
            if y1-y0 < height*.45 or any(s[1] > y0+height*.11 or s[3] < y1-height*.11 for s in (left, right)):
                continue
            candidates.append((x0, y0, x1, y1))
    return max(candidates, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), default=None)


def _direction(ink, inner, outer, y, half_height):
    lo, hi = sorted((inner, outer))
    profile = ink[max(0, y-half_height):y+half_height+1, lo:hi].sum(axis=0)
    if inner < outer:
        profile = profile[::-1]
    length = len(profile)
    if length < 12:
        return "unknown"
    # Read the extra vertical ink of each arrowhead relative to the wire shaft.
    baseline = max(1, float(np.median(profile[length//3:2*length//3])))
    span = max(4, length//4)
    threshold = max(baseline+2, baseline*1.55)
    outgoing = np.count_nonzero(profile[:span] >= threshold) >= 2
    incoming = np.count_nonzero(profile[-span:-2] >= threshold) >= 2
    return {(True, True): "inout", (True, False): "in", (False, True): "out"}.get(
        (incoming, outgoing), "unknown",
    )


def _terminals(ink, body, side):
    height, width = ink.shape
    x0, y0, x1, y1 = body
    inner = x0 if side == "left" else x1
    skip = max(2, width//250)
    lo, hi = (max(0, x0-width//4), x0-skip) if side == "left" else (x1+skip, min(width, x1+width//4))
    if hi-lo < 10:
        return []
    faces = _strokes(ink[y0:y1, lo:hi], max(8, int(width*.042)), True)
    pins = []
    for a, top, b, bottom in sorted(faces, key=lambda r: r[1]):
        a, b = a+lo, b+lo
        if bottom-top > height*.024:
            continue
        attached = b >= hi-width*.012 if side == "left" else a <= lo+width*.012
        if not attached:
            continue
        outer = a if side == "left" else b
        y = y0+(top+bottom)//2
        if pins and y-pins[-1]["y"] < height*.010:
            continue
        direction = _direction(ink, inner, outer, y, max(3, (y1-y0)//100))
        pins.append({"side": side, "y": y, "x": outer, "direction": direction})
    return pins


def _braces(ink, body, pins):
    height, width = ink.shape
    _, y0, _, y1 = body
    left = pins[0]["side"] == "left"
    outer = min(pin["x"] for pin in pins) if left else max(pin["x"] for pin in pins)
    estimate = outer+round(width*(-.20 if left else .10))
    margin = round(width*.075)
    lo, hi = max(0, estimate-margin), min(width, estimate+margin)
    if hi-lo < 5:
        return []
    region = ink[y0:y1, lo:hi]
    expanded = cv2.dilate(region, np.ones((1, max(3, round(width*.014))), np.uint8))
    bridge = max(4, round(height*.022))
    vertical = cv2.morphologyEx(expanded, cv2.MORPH_CLOSE, np.ones((bridge, 1), np.uint8))
    vertical = cv2.morphologyEx(vertical, cv2.MORPH_OPEN, np.ones((max(7, round(height*.025)), 1), np.uint8))
    col = int(np.argmax(vertical.sum(axis=0)))
    if vertical[:, col].sum() < (y1-y0)*.20:
        return []
    changes = np.diff(np.pad(vertical[:, col].astype(np.int16), (1, 1)))
    begins, ends = np.flatnonzero(changes > 0)+y0, np.flatnonzero(changes < 0)+y0
    groups = []
    for top, bottom in zip(begins, ends):
        rows = [i for i, pin in enumerate(pins, 1) if top <= pin["y"] <= bottom]
        if len(rows) >= 2:
            groups.append({"side": pins[0]["side"], "x": lo+col, "y0": int(top), "y1": int(bottom),
                           "first": rows[0], "last": rows[-1], "label": ""})
    return groups


def detect_pinout(image_bytes):
    """Find a package outline and rows of wires actually attached on both sides."""
    if not image_bytes:
        return None
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or min(image.shape) < 90:
        return None
    scale = min(1.0, 1500/max(image.shape))
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    body = _package(ink)
    if not body:
        return None
    left, right = (_terminals(ink, body, side) for side in ("left", "right"))
    if min(len(left), len(right)) < 4 or len(left)+len(right) > 128:
        return None
    log.info("Pinout outline contains %d left and %d right wires", len(left), len(right))
    return image, body, left, right, _braces(ink, body, left), _braces(ink, body, right)


def _reading_sheet(image, body, pins, groups):
    height, width = image.shape
    x0, _, x1, _ = body
    left = pins[0]["side"] == "left"
    interior = max(22, int(width*.028))
    start, end = (0, x0+interior) if left else (x1-interior, width)
    y_values = [pin["y"] for pin in pins]
    pitch = int(np.median(np.diff(y_values)))
    strip_width, row_height = 530, 40
    overview = Image.fromarray(image)
    overview.thumbnail((630, row_height*len(pins)))
    sheet_height = max(overview.height+9+52*len(groups), row_height*len(pins))
    sheet = Image.new("L", (strip_width+overview.width+12, sheet_height), 255)
    sheet.paste(overview, (strip_width+12, 0))
    pen = ImageDraw.Draw(sheet)
    for index, y in enumerate(y_values):
        top = max(0, y-int(pitch*.60), (y_values[index-1]+y)//2 if index else 0)
        bottom = min(height, y+int(pitch*.52)+1, (y_values[index+1]+y)//2 if index+1 < len(pins) else height)
        strip = Image.fromarray(image[top:bottom, start:end])
        factor = min((strip_width-38)/strip.width, (row_height-3)/strip.height)
        strip = strip.resize((max(1, round(strip.width*factor)), max(1, round(strip.height*factor))))
        y0 = index*row_height
        pen.text((4, y0+10), f"{index+1:02d}", fill=0)
        sheet.paste(strip, (31, y0+(row_height-strip.height)//2))
        pen.line((0, y0+row_height-1, strip_width-1, y0+row_height-1), fill=215)
    for index, group in enumerate(groups):
        x = group["x"]
        y = (group["y0"]+group["y1"])//2
        guard = round(width*.014)
        lo, hi = (0, max(1, x-guard)) if left else (min(width-1, x+guard), width)
        half = max(pitch, round(height*.065))
        label = Image.fromarray(image[max(0, y-half):min(height, y+half), lo:hi])
        label.thumbnail((max(48, overview.width-75), 47))
        label_y = overview.height+9+index*52
        pen.text((strip_width+16, label_y+12), f"{group['first']}-{group['last']}", fill=0)
        sheet.paste(label, (strip_width+70, label_y))
    buffer = BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue()


def _read_side(image, body, pins, groups, target_lang, infer):
    from src.assembler.diagram_reconstructor import _extract_json_object

    side = pins[0]["side"]
    ranges = ", ".join(f"{group['first']}–{group['last']}" for group in groups) or "none"
    prompt = (
        f"Transcribe the {len(pins)} numbered strips of the {side} side of the IC pinout. "
        "The left pane is the strips. Use the full figure on the right for context. "
        "Each strip shows one pin. Read the small physical pin number INSIDE the chip and "
        "the signal name OUTSIDE the chip. Preserve subscripts as digits, especially zero at the start of numbered buses. "
        "Compare matching letter shapes across the full figure to distinguish O from D. "
        "The strip's gray separator and row number on the "
        "far left are annotations and never physical pin numbers. Preserve identifiers exactly. "
        "Set active_low=true when a printed bar is above the signal name. Resolve the direction "
        "from the actual horizontal arrows, not the signal name: toward the chip is in, away is out, "
        "and arrows at both ends are inout. Use unknown for obscured arrowheads. "
        f"Below the full figure are separate close-ups of the {side} brace labels with row ranges: {ranges}. "
        f"Read the labels from those close-ups and translate them into {target_lang}. "
        "Return JSON with keys chip, pins, groups. "
        'A pins item is the array [row, number, "name", "direction", active_low], e.g. '
        '[1,18,"TEXT","in",false]. A groups item is [first_row,last_row,"group name"]. '
        "Use null for an unreadable pin number. Do not fill in unreadable values from memory."
    )
    response = infer(_reading_sheet(image, body, pins, groups), prompt)
    result = _extract_json_object(response or "") or {}
    rows = result.get("pins")
    rows = rows if isinstance(rows, list) else []
    log.info("Pinout %s transcription returned %d characters and %d rows", side, len(response or ""), len(rows))
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 5:
            continue
        slot, number, name, direction, inversion = row
        if type(slot) is not int or not 1 <= slot <= len(pins) or slot in seen:
            continue
        seen.add(slot)
        pin = pins[slot-1]
        number = str(number or "").strip()
        name = " ".join(str(name or "").split())[:42]
        active_low = inversion is True or name.startswith(("/", "~"))
        pin.update(number=number if re.fullmatch(r"[A-Z]?\d{1,3}", number) else "", name=name.lstrip("/~"),
                   active_low=active_low)
        if pin["direction"] == "unknown" and direction in ("in", "out", "inout"):
            pin["direction"] = direction
    raw_groups = result.get("groups")
    detected = {(group["first"], group["last"]): group for group in groups}
    for group in raw_groups if isinstance(raw_groups, list) else []:
        if not isinstance(group, list) or len(group) != 3:
            continue
        first, last, label = group
        label = str(label or "").strip()[:42]
        if type(first) is int and type(last) is int and label and (first, last) in detected:
            detected[first, last]["label"] = label
    return str(result.get("chip") or "").strip()[:42], groups


def read_pinout(detected, target_lang, caption, infer):
    image, body, left, right, groups_left, groups_right = detected
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(_read_side, image, body, pins, groups, target_lang, infer)
                   for pins, groups in ((left, groups_left), (right, groups_right))]
        (left_name, left_groups), (right_name, right_groups) = [task.result() for task in results]
    pins = left+right
    for pin in pins:
        pin.setdefault("name", "")
        pin.setdefault("number", "")
        pin.setdefault("active_low", False)
    counts = Counter(pin["number"] for pin in pins if pin["number"])
    for pin in pins:
        if counts[pin["number"]] > 1:
            pin["number"] = ""
    labeled = sum(bool(pin["name"] and pin["number"]) for pin in pins)
    log.info("Read %d distinct labeled pin numbers out of %d wires", labeled, len(pins))
    if labeled < .75*len(pins):
        return None
    title = left_name or right_name or re.sub(r"^(?:fig(?:ure)?\.?\s+[\d.-]+\s*:\s*)", "", caption, flags=re.I)
    height, width = image.shape
    return {"width": width, "height": height, "body": list(body), "chip": title or "IC", "pins": pins,
            "groups": left_groups+right_groups}


def pinout_to_tikz(pinout):
    from src.assembler.diagram_reconstructor import _tex_escape

    x0, y0, x1, y1 = pinout["body"]
    width, height = pinout["width"], pinout["height"]
    unit = 145/width
    lines = [
        rf"\begin{{tikzpicture}}[x={unit:.5f}mm,y=-{unit:.5f}mm,>=Latex,",
        r"  pin/.style={font=\sffamily\fontsize{6}{7}\selectfont,inner sep=1pt},",
        r"  group/.style={pin,align=center,text width=14mm}]",
        rf"  \useasboundingbox (0,0) rectangle ({width},{height});",
        rf"  \draw[semithick] ({x0},{y0}) rectangle ({x1},{y1});",
        rf"  \node[font=\sffamily\small] at ({(x0+x1)/2},{(y0+y1)/2}) {{{_tex_escape(pinout['chip'])}}};",
    ]
    for pin in pinout["pins"]:
        left = pin["side"] == "left"
        inner, outer, y = x0 if left else x1, pin["x"], pin["y"]
        arrow = {"in": "->", "out": "<-", "inout": "<->"}.get(pin["direction"], "-")
        lines.append(rf"  \draw[{arrow},thin] ({outer},{y}) -- ({inner},{y});")
        name = _tex_escape(pin["name"])
        if pin["active_low"]:
            name = rf"$\overline{{\text{{{name}}}}}$"
        lines.append(rf"  \node[pin,anchor={'east' if left else 'west'}] at ({outer},{y}) {{{name}}};")
        lines.append(rf"  \node[pin,anchor={'west' if left else 'east'}] at ({inner},{y}) {{{pin['number']}}};")
    for group in pinout["groups"]:
        left = group["side"] == "left"
        a, b = group["y0"], group["y1"]
        m = (a+b)/2
        x = group["x"]
        tip = round(x+width*(-.012 if left else .012), 2)
        offset = height*.009
        lines.append(rf"  \draw[thin] ({x},{a}) -- ({x},{m-offset}) -- ({tip},{m}) -- ({x},{m+offset}) -- ({x},{b});")
        if group["label"]:
            lines.append(rf"  \node[group,anchor={'east' if left else 'west'}] at ({tip},{m}) {{{_tex_escape(group['label'])}}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)
