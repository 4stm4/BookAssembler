"""Corroborate numeric cells with a configured local OCR model."""

from html.parser import HTMLParser
import re

import cv2

from src.agents import call_infer


class _Rows(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.cell = None
        self.table = False
        self.invalid = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.invalid |= self.table or bool(self.rows)
            self.table = True
        elif tag == "tr" and self.table:
            self.invalid |= self.row is not None
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.invalid |= self.cell is not None or any(
                key in {"rowspan", "colspan"} and value != "1" for key, value in attrs)
            self.cell = []
        elif self.cell is not None and tag in {"sup", "sub"}:
            self.cell.append("^{" if tag == "sup" else "_{")
        elif self.cell is not None and tag == "br":
            self.cell.append("\n")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"sup", "sub"} and self.cell is not None:
            self.cell.append("}")
        elif tag in {"td", "th"} and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.invalid |= self.cell is not None
            self.rows.append(self.row)
            self.row = None
            self.cell = None
        elif tag == "table":
            self.invalid |= self.row is not None
            self.table = False


def _numeric_rows(text, headers, *, labelled):
    if not text or len(text) > 10000:
        return None
    parser = _Rows()
    parser.feed(text)
    parser.close()
    length = len(headers) + int(labelled)
    if parser.invalid or parser.table or len(parser.rows) != 2 or any(len(row) != length for row in parser.rows):
        return None
    first, second = (row[int(labelled):] for row in parser.rows)
    if sum(bool(value) for value in headers) < .6 * len(headers):
        return None
    if any(not actual.isdecimal() or (expected and expected != actual)
           for expected, actual in zip(headers, first, strict=True)):
        return None
    return second


_MARKS = str.maketrans("–—-º⁄", "−−−°/")
_ALLOWED = re.compile(r"[+−]?(?:[0-9]{1,4}(?:[.,/][0-9]{1,4})?|[0-9]{0,4}½)°?")


def _readings(text, *, mixed=False, prior=""):
    """Keep ambiguous flattened fractions as alternatives until visually corroborated."""
    if not text or len(text) > 80:
        return set()
    text = text.strip().strip("$").replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "").strip()
    if "\n" in text or "\r" in text:
        return set()
    text = re.sub(r"\\(?:mathrm|text)\s*\{\s*([0-9]+)\s*}", r"\1", text).translate(_MARKS)
    text = re.sub(r"<sup>([0-9°]+)</sup>", r"^{\1}", text, flags=re.I)
    text = re.sub(r"<sub>([0-9]+)</sub>", r"_{\1}", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s+1\s*/\s*2", "½", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"(?:\^\{(?:\\circ|0|o|°)\}|\^(?:\\circ|0|o|°)|⁰)$", "°", text)
    # A numeral 1 in a small raised fraction can be transcribed as a
    # prime. Use it only to confirm an independently read mixed half.
    prefix = re.fullmatch(r"([+−]?[0-9]+)½°?", prior)
    if mixed and prefix:
        stem = re.escape(prefix[1])
        text = re.sub(rf"^{stem}(?:\^\{{\\prime\}}|['′])/(?:_\{{?2\}}?|2)(?=°?$)",
                      prefix[1] + "½", text)
    text = re.sub(r"\\(?:d?frac)\{1\}\{2\}|(?:\^\{?1\}?|¹)/(?:_\{?2\}?|₂|2)|_\{?2\}?\^\{?1\}?",
                  "½", text)
    text = re.sub(r"^([+−]?)1/2(°?)$", r"\1½\2", text)
    if not _ALLOWED.fullmatch(text):
        return set()
    variants = {text}
    if match := re.fullmatch(r"([+−]?)([0-9]{1,4})1/2(°?)", text):
        half = f"{match[1]}{match[2]}½{match[3]}"
        return {half} if mixed else variants | {half}
    if mixed and prefix and text == prefix[1] + "/2°":
        return {prior.rstrip("°") + "°"}
    return variants


def _submit(provider, tile, prompt, limit):
    if not tile.size:
        return None
    ok, buffer = cv2.imencode(".png", tile)
    if not ok:
        return None
    return call_infer(provider.url, "ocr", buffer.tobytes(), prompt, kind="ollama", model=provider.model,
                      timeout=180, max_new_tokens=limit)


def _cell_view(gray, box, *, tight):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    margin = max(2, round((.095 if tight else .055) * w))
    top, bottom = (round(.40 * h), round(.85 * h)) if tight else (round(.21 * h), round(.91 * h))
    tile = gray[y0 + top:y0 + bottom, x0 + margin:x1 - margin]
    if not tile.size:
        return tile
    tile = cv2.normalize(tile, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.copyMakeBorder(tile, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def _view_of_columns(gray, boxes, start, end):
    columns = [box for row in boxes for box in row[start:end]]
    x0 = min(box[0] for box in columns)
    x1 = max(box[2] for box in columns)
    y0 = min(box[1] for box in columns)
    y1 = max(box[3] for box in columns)
    return gray[y0:y1, x0:x1]


def _agreement(*observations):
    candidates = set().union(*observations)
    counts = {text: sum(text in seen for seen in observations) for text in candidates}
    high = max(counts.values(), default=0)
    best = [text for text, count in counts.items() if count == high]
    return best[0] if high >= 2 and len(best) == 1 else None


def reread_numeric_cells(gray, boxes, values, provider, *, mixed_cells=()):
    """Reread a measured grid, checking both printed column identifiers and independent crops."""
    head, body = values
    if not 6 <= len(head) <= 18:
        return {"status": "skipped"}
    unavailable = False

    def request(tile, prompt, limit):
        nonlocal unavailable
        answer = _submit(provider, tile, prompt, limit)
        unavailable |= answer is None
        return answer

    text = request(_view_of_columns(gray, boxes, 0, len(head)), "Table Recognition:", 430)
    proposals = _numeric_rows(text, head[1:], labelled=True)
    if proposals is None:
        return {"status": "unavailable" if text is None else "unmatched_grid"}
    updated = []
    compact_views = {}
    for index, proposal in enumerate(proposals, start=1):
        args = {"mixed": index in mixed_cells, "prior": body[index]}
        supported = _readings(proposal, **args)
        if not supported or body[index] in supported:
            continue
        start = 1 + ((index - 1) // 4) * 4
        end = min(len(head), start + 4)
        if start not in compact_views:
            text = request(_view_of_columns(gray, boxes, start, end), "Table Recognition:", 200)
            compact_views[start] = _numeric_rows(text, head[start:end], labelled=False)
        compact = compact_views[start]
        neighboring = _readings(compact[index - start], **args) if compact else set()
        value = _agreement(supported, neighboring)
        if not value:
            tight = _cell_view(gray, boxes[1][index], tight=True)
            wide = _cell_view(gray, boxes[1][index], tight=False)
            first = _readings(request(tight, "Formula Recognition:", 45), **args)
            second = _readings(request(wide, "Text Recognition:", 45), **args)
            value = _agreement(supported, neighboring, first, second)
        if not value:
            continue
        if value != body[index]:
            body[index] = value
            updated.append(index)
    return {"status": "unavailable" if unavailable else "received", "columns": updated}
