"""OCR of calibrated scales with the same labels printed on both sides."""

import re
from random import Random
from statistics import median

import cv2
import numpy as np

from src.corpus.numeric_vision import _Rows, _submit


def _ticks(gray):
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    height, width = ink.shape

    def rules(left, right):
        score = ink[:, round(left * width):round(right * width)].mean(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, score >= .68, False]))
        joined = []
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if joined and a - joined[-1][1] <= max(2, .004 * height):
                joined[-1] = (joined[-1][0], int(b))
            else:
                joined.append((int(a), int(b)))
        return [(a, b) for a, b in joined if b - a >= 2]

    left, right = rules(.14, .285), rules(.695, .80)
    pairs = []
    for a, b in left:
        nearby = [(c, d) for c, d in right if abs(c - a) <= .01 * height]
        if nearby:
            c, d = min(nearby, key=lambda edge: abs(edge[0] - a))
            pairs.append((a, c, max(b, d)))
    if len(pairs) < 6:
        return None
    gaps = np.diff([row[0] for row in pairs])
    pitch = int(median(gaps))
    if not .025 * height <= pitch <= .18 * height:
        return None
    runs = np.split(np.arange(len(pairs)), np.flatnonzero(abs(gaps - pitch) > .12 * pitch) + 1)
    run = max(runs, key=len)
    if len(run) < 6 or run[-1] == len(pairs) - 1:
        return None
    below = [end for y, _, end in pairs[run[-1] + 1:] if y < .95 * height]
    return ([pairs[i][:2] for i in run], pitch, max(below) + 2) if below else None


def _read_labels(provider, tile, count):
    if not tile.size:
        return None
    strip = cv2.copyMakeBorder(tile, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    text = _submit(provider, strip, "Text Recognition:", max(24, 11 * count)) or ""
    parts = text.split()
    if len(parts) == count and all(re.fullmatch(r"[0-9]{1,3}", part) for part in parts):
        return parts
    return None


def _shuffled_labels(gray, rows, pitch, provider):
    """Repeat the read using each physical tick as a separate pair of crops."""
    width = gray.shape[1]
    order = list(range(len(rows)))
    Random(42).shuffle(order)
    sheet = np.full((85 * len(rows) + 1, 321), 255, np.uint8)
    for position, index in enumerate(order):
        for column, (side, bounds) in enumerate(((1, (.62, .88)), (0, (.09, .36)))):
            left, right = (round(f * width) for f in bounds)
            y = rows[index][side]
            tile = gray[y - round(.29 * pitch):y - 1, left:right].copy()
            _, ink = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            rail = (ink.mean(axis=0) > .70).astype(np.uint8)[None, :]
            tile[:, cv2.dilate(rail, np.ones((1, 5), np.uint8))[0] != 0] = 255
            if (scale := min(1, 114 / tile.shape[1], 50 / tile.shape[0])) < 1:
                tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            x, y = 25 + column * 160, 19 + position * 85
            sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    sheet[::85, :] = 0
    sheet[:, ::160] = 0
    text = _submit(provider, sheet, "Table Recognition:", 30 * len(rows) + 80)
    if not text or len(text) > 10_000:
        return {}
    parser = _Rows()
    parser.feed(text)
    parser.close()
    if (parser.invalid or parser.table or len(parser.rows) != len(rows)
            or any(len(row) != 2 or not all(re.fullmatch(r"[0-9]{1,3}", cell) for cell in row)
                   for row in parser.rows)):
        return {}
    return {index: (left, right) for index, (right, left) in zip(order, parser.rows, strict=True)}


def _looped_digits(tile):
    """Distinguish a looped eight from a two when a tick touches its baseline."""
    height, width = tile.shape
    if height < 14 or width < 20:
        return None
    threshold, _ = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    votes = 0
    for contrast in (.87, 1, 1.07):
        ink = (tile <= threshold * contrast).astype(np.uint8)
        contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        holes = []
        for contour, (_, _, _, parent) in zip(contours, hierarchy[0], strict=True):
            if parent < 0:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if not .075 * height <= h <= .54 * height or not .055 * height <= w <= .42 * height:
                continue
            cx, cy = x + w / 2, y + h / 2
            if .18 * width <= cx <= .87 * width and cv2.contourArea(contour) >= .003 * height**2:
                holes.append((cx, cy, w, h, parent))
        zeros = [hole for hole in holes if hole[2] >= .17 * height and hole[3] >= .27 * height]
        if not zeros:
            continue
        cx, cy, w, _, _ = max(zeros)
        lobes = sorted((h for h in holes if cx - .64 * height < h[0] <= cx - .13 * height), key=lambda h: h[1])
        if len(lobes) != 2:
            continue
        upper, lower = lobes
        if (upper[4] == lower[4] and upper[1] < cy < lower[1]
                and .20 * height <= lower[1] - upper[1] <= .59 * height
                and abs(lower[0] - upper[0]) <= .26 * height
                and max(upper[2], lower[2]) <= 1.24 * w):
            votes += 1
    return "80" if votes >= 2 else None


def _contour_pair(gray, row, pitch):
    width = gray.shape[1]
    values = []
    for y, (start, end) in zip(row, ((.12, .31), (.66, .85)), strict=True):
        # Keep a few pixels of the tick to retain a loop closed against it.
        tile = gray[y - round(.27 * pitch):y + round(.05 * pitch), round(start * width):round(end * width)]
        values.append(_looped_digits(tile))
    return values[0] if values[0] and values[0] == values[1] else None


def read_paired_scale(gray, provider):
    """Return only labels corroborated by separate readings of the printed scale."""
    if provider is None or min(gray.shape) < 60 or not (layout := _ticks(gray)):
        return None
    rows, pitch, caption_top = layout
    top = max(0, min(rows[0]) - round(.60 * pitch))
    bottom = max(rows[-1]) + round(.11 * pitch)
    width = gray.shape[1]

    def column(edges):
        x, end = (round(fraction * width) for fraction in edges)
        return _read_labels(provider, gray[top:bottom, x:end], len(rows))

    bounds = ((.145, .307), (.663, .823))
    left, right = (column(edges) for edges in bounds)
    if not left or not right:
        return None
    # Disputed rows get a wider comparison of the individual printed
    # labels. Do not fill unread numbers from the spacing of the scale.
    agreed = {i: (a, b) for i, (a, b) in enumerate(zip(left, right, strict=True)) if a == b}
    crosscheck = _shuffled_labels(gray, rows, pitch, provider) if len(agreed) < len(rows) else {}
    if sum(crosscheck.get(index) == pair for index, pair in agreed.items()) < .7 * len(agreed):
        crosscheck = {}
    verified = []
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        if a == b:
            verified.append((a, b))
            continue
        pair = crosscheck.get(index)
        if pair and pair[0] == pair[1] and pair[0] in {a, b}:
            verified.append(pair)
            continue
        if (len(a) == len(b) == 2 and a[1:] == b[1:]
                and (shaped := _contour_pair(gray, rows[index], pitch)) in {a, b}):
            verified.append((shaped, shaped))
            continue
        for side, other in enumerate((b, a)):
            x, end = (round(f * width) for f in bounds[side])
            tick = rows[index][side]
            single = _read_labels(provider, gray[tick - round(.34 * pitch):tick + 1, x:end], 1)
            if single == [other]:
                verified.append((other, other))
                break
    if len(verified) < .8 * len(rows):
        return None
    return verified, caption_top
