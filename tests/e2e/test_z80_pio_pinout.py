"""Live Z80 PIO scan → BookAssembler → KRM → native vector PDF.

On rpi5, set BOOKASSEMBLER_E2E_URL to an isolated engine and
BOOKASSEMBLER_Z80_SOURCE to programming_the_z80_3rd_edition.pdf.
The test uploads just the original PDF leaf that contains Figure 7.6.
"""

import os
import re
import time

import httpx
import pymupdf as fitz
import pytest


MIN_SIMILARITY = .80
SOURCE_LEAF = 514  # Zero-based PDF index, printed page 516 in the original edition.
# Each row is read from the scan. The y pixel is measured at 165 DPI.
LEFT = [
    (19, "D0", "inout", 135), (20, "D1", "inout", 152), (1, "D2", "inout", 169),
    (40, "D3", "inout", 186), (39, "D4", "inout", 203), (38, "D5", "inout", 220),
    (3, "D6", "inout", 238), (2, "D7", "inout", 256), (6, "BASEL", "in", 292),
    (5, "CDSEL", "in", 309), (4, "CE", "in", 342), (37, "M1", "in", 359),
    (36, "IORQ", "in", 376), (35, "RD", "in", 394), (23, "INT", "out", 433),
    (24, "IEI", "in", 451), (22, "IEO", "out", 470), (25, "CLK", "in", 503),
    (26, "VCC", "in", 542), (11, "GND", "in", 559),
]
RIGHT = [
    (18, "ARDY", "out", 133), (16, "ASTB", "in", 150), (15, "A0", "inout", 201),
    (14, "A1", "inout", 219), (13, "A2", "inout", 236), (12, "A3", "inout", 254),
    (10, "A4", "inout", 272), (9, "A5", "inout", 290), (8, "A6", "inout", 308),
    (7, "A7", "inout", 326), (27, "B0", "inout", 379), (28, "B1", "inout", 397),
    (29, "B2", "inout", 415), (30, "B3", "inout", 432), (31, "B4", "inout", 450),
    (32, "B5", "inout", 468), (33, "B6", "inout", 486), (34, "B7", "inout", 504),
    (21, "BRDY", "out", 538), (17, "BSTB", "in", 557),
]
ACTIVE_LOW = {4, 16, 17, 23, 35, 36, 37}
GROUPS = {
    ("left", 1, 8): r"ШИНА.*ДАНН|DATABUS",
    ("left", 9, 14): r"PIO|ПИО|ПАРАЛЛЕЛЬН",
    ("left", 15, 17): r"ПРЕРЫВАН|INTERRUPT",
    ("left", 19, 20): r"ПИТАН|POWER",
    ("right", 1, 10): r"(?:ПОРТ|PORT)[AА]",
    ("right", 11, 20): r"(?:ПОРТ|PORT)[BВБ]",
}
LABEL_ALIASES = {
    "PORTBASEL": "BASEL", "PORTBSEL": "BASEL", "CONTROLDATASEL": "CDSEL",
    "CHIPENABLE": "CE", "INTENABLEIN": "IEI", "INTENABLEOUT": "IEO",
    "5V": "VCC", "PHI": "CLK", "Φ": "CLK", "Ø": "CLK", "CLOCK": "CLK",
}


def _label(text):
    key = re.sub(r"[^\w]", "", text.upper()).replace("_", "")
    return LABEL_ALIASES.get(key, key)


def _walk(nodes):
    for node in nodes:
        yield node
        yield from _walk(node.get("children") or [])


def _json(response):
    assert response.is_success, f"{response.status_code}: {response.text[:1500]}"
    return response.json()


def _pin_scores(pinout):
    pins = pinout["pins"]
    expected = {n: (side, name, direction, (y-116)/460) for side, rows in (("left", LEFT), ("right", RIGHT))
                for n, name, direction, y in rows}
    by_number = {int(pin["number"]): pin for pin in pins if pin["number"].isdigit()}
    assert len(by_number) == sum(pin["number"].isdigit() for pin in pins), "duplicate physical pin numbers"
    _, y0, _, y1 = pinout["body"]
    matched = expected.keys() & by_number.keys()
    divisor = max(len(pins), len(expected))
    pair_hits = sum(_label(by_number[n]["name"]) == expected[n][1] for n in matched)
    wrong = [(n, expected[n][1], by_number[n]["name"]) for n in matched if _label(by_number[n]["name"]) != expected[n][1]]
    routing_hits = sum(by_number[n]["direction"] == expected[n][2] for n in matched)
    position_hits = sum(by_number[n]["side"] == expected[n][0] and
                        abs((by_number[n]["y"]-y0)/(y1-y0)-expected[n][3]) < .016 for n in matched)
    active = {n for n, pin in by_number.items() if pin["active_low"]}
    braces = {(group["side"], group["first"], group["last"]): _label(group["label"]) for group in pinout["groups"]}
    group_label_hits = sum(bool(re.search(pattern, braces.get(span, ""))) for span, pattern in GROUPS.items())
    scores = {
        "pin number + label": pair_hits/divisor,
        "arrow direction": routing_hits/divisor,
        "side + row": position_hits/divisor,
        "active-low marks": 2*len(active & ACTIVE_LOW)/(len(active)+len(ACTIVE_LOW)),
        "pin group spans": 2*len(braces.keys() & GROUPS.keys())/(len(braces)+len(GROUPS)),
        "pin group labels": group_label_hits/max(len(braces), len(GROUPS)),
    }
    print(f"KRM similarity={scores}, missing={sorted(expected.keys()-matched)}, mismatched labels={wrong}")
    print("Arrow differences:", [(n, expected[n][2], by_number[n]["direction"]) for n in matched
                                if by_number[n]["direction"] != expected[n][2]])
    print("Pin groups:", sorted(braces.items()))
    return scores


def _pdf_geometry(page):
    paths = page.get_drawings()
    rects = [item[1] for path in paths for item in path["items"] if item[0] == "re"]
    for path in paths:
        items = path["items"]
        if len(items) != 4 or any(item[0] != "l" for item in items):
            continue
        sides = [(start, end) for _, start, end in items]
        closed = all(abs(end-next_side[0]) < .2 for (_, end), next_side in zip(sides, sides[1:]+sides[:1]))
        horizontal = sum(abs(a.y-b.y) < .2 for a, b in sides)
        vertical = sum(abs(a.x-b.x) < .2 for a, b in sides)
        if closed and horizontal == vertical == 2:
            rects.append(path["rect"])
    bodies = [r for r in rects if r.height > 65 and .40 < r.width/r.height < .57]
    assert len(bodies) == 1, "expected the DIP body as a vector rectangle"
    body = bodies[0]
    tips = [p["rect"] for p in paths if [item[0] for item in p["items"]] == ["c", "l", "c"]]
    positions = {"left": [], "right": []}
    for path in paths:
        if len(path["items"]) != 1 or path["items"][0][0] != "l":
            continue
        _, start, end = path["items"][0]
        left, right = sorted((start.x, end.x))
        if abs(start.y-end.y) > .4 or not .14 < (right-left)/body.width < .36:
            continue
        for tip in tips:
            if abs(start.y-(tip.y0+tip.y1)/2) < .2:
                if abs(tip.x1-left) < .2:
                    left = tip.x0
                if abs(tip.x0-right) < .2:
                    right = tip.x1
        y = (start.y-body.y0)/body.height
        if 0 < y < 1 and abs(right-body.x0) < 3.0:
            positions["left"].append(y)
        if 0 < y < 1 and abs(left-body.x1) < 3.0:
            positions["right"].append(y)
    hits = 0
    for side, rows in (("left", LEFT), ("right", RIGHT)):
        candidates = list(positions[side])
        for *_, y in rows:
            if candidates:
                expected = (y-116)/460
                closest = min(candidates, key=lambda value: abs(expected-value))
                if abs(closest-expected) < .016:
                    hits += 1
                    candidates.remove(closest)
    return 2*hits/(len(LEFT)+len(RIGHT)+sum(map(len, positions.values())))


def test_z80_pio_pinout_matches_original_scan(tmp_path):
    config = (os.environ.get("BOOKASSEMBLER_E2E_URL"), os.environ.get("BOOKASSEMBLER_Z80_SOURCE"))
    if not any(config):
        pytest.skip("requires an isolated rpi5 engine and the original Z80 source PDF")
    assert all(config), "set both BOOKASSEMBLER_E2E_URL and BOOKASSEMBLER_Z80_SOURCE"
    server, source = config
    api = server.rstrip("/") + "/api/v1"
    with fitz.open(source) as book, fitz.open() as leaf:
        assert book[SOURCE_LEAF].search_for("Z80 PIO pinout"), "wrong PDF edition or leaf"
        leaf.insert_pdf(book, from_page=SOURCE_LEAF, to_page=SOURCE_LEAF)
        upload = ("z80-pio-figure-7-6.pdf", leaf.tobytes(), "application/pdf")
    with httpx.Client(trust_env=False) as session:
        job = _json(session.post(api+"/documents/upload", files={"file": upload}, timeout=90))["job_id"]
        base = api+f"/jobs/{job}"
        deadline = time.monotonic()+600
        while time.monotonic() < deadline:
            progress = _json(session.get(base+"/progress", timeout=20))
            status = str(progress["status"]).lower()
            if status == "completed":
                break
            assert status != "failed", progress
            time.sleep(3)
        else:
            pytest.fail(f"upload processing did not finish: {progress}")
        blocks = list(_walk(_json(session.get(base+"/result", timeout=40))["containers"]))
        matches = [n for n in blocks if n["type"] == "DiagramBlock" and "7.6" in n.get("caption_text", "")]
        assert len(matches) == 1, [(n["type"], n.get("caption_text")) for n in blocks if "caption_text" in n]
        block_id = matches[0]["id"]
        result = _json(session.post(base+f"/diagram/{block_id}/reconstruct", timeout=520,
                                    json={"target_lang": "Russian", "force": True}))
        assert result["vector_output"] and result["topology_reviewed"]
        assert result["model"]["diagram_type"] == "pinout" and "pinout" in result["model"]
        scores = _pin_scores(result["model"]["pinout"])
        stored = next(n for n in _walk(_json(session.get(base+"/result", timeout=40))["containers"]) if n["id"] == block_id)
        assert stored["metadata"]["diagram_model"] == result["model"]
        assert stored["metadata"]["diagram_tikz"] == result["tikz"]
        assembled = _json(session.post(base+"/assemble", json={"target_lang": "Russian"}, timeout=160))
        pdf = session.get(server.rstrip("/")+assembled["download_url"], timeout=40)
        assert pdf.is_success
    (tmp_path/"pio.pdf").write_bytes(pdf.content)
    with fitz.open(stream=pdf.content, filetype="pdf") as output:
        assert len(output) == 1
        page = output[0]
        assert "Z80" in page.get_text()
        assert not page.get_image_info(), "the figure must be composed of vector paths and text"
        scores["vector PDF geometry"] = _pdf_geometry(page)
        print(f"PDF geometry={scores['vector PDF geometry']:.1%}")
        page.get_pixmap(dpi=150).save(tmp_path/"pio.png")
    assert min(scores.values()) >= MIN_SIMILARITY, scores
