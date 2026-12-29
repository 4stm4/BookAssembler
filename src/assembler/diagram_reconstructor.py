"""Structured logic/block diagram reconstruction (Vision -> Netlist + Mermaid + TikZ).

Turns scanned hardware diagrams (logic gates, latches, registers, pinouts, block
diagrams) into a validated structured graph of nodes, signal edges, pin/signal
descriptions in the target language, deterministic Mermaid markup, and
guaranteed-compilable vector TikZ for XeLaTeX PDF assembly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import textwrap
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

VALID_NODE_KINDS = frozenset({"input", "output", "gate", "register", "bus", "block"})
VALID_DIAGRAM_TYPES = frozenset(
    {"block_diagram", "logic_schematic", "timing_diagram", "pinout", "flowchart"}
)
VALID_DIRECTIONS = frozenset({"in", "out", "inout", "internal"})

MAX_NODES = 32
MAX_EDGES = 64
MAX_SIGNALS = 48


def _cache_dir() -> str:
    base = os.environ.get("KAE_SSD_PATH") or os.environ.get("KAE_DATA_DIR", ".kae")
    return os.path.join(base, "cache", "diagrams")


def _cache_key(
    image_bytes: bytes,
    labels: List[str],
    caption: str,
    target_lang: str,
    model_id: str,
) -> str:
    h = hashlib.sha256()
    h.update(b"kae-diagram-v2\0")
    h.update(image_bytes)
    h.update(json.dumps({"labels": labels, "caption": caption, "lang": target_lang, "model": model_id}, sort_keys=True).encode())
    return h.hexdigest()


def _cache_read(key: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(_cache_dir(), f"{key}.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _cache_write(key: str, data: Dict[str, Any]) -> None:
    directory = _cache_dir()
    try:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"{key}.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
    except OSError:
        log.warning("Could not cache diagram reconstruction under %s", directory)


def _build_prompt(labels: List[str], caption: str, target_lang: str) -> str:
    hint_parts = []
    if caption:
        hint_parts.append(f"Caption: {caption}")
    if labels:
        clean = [s.strip() for s in labels if s and s.strip()][:40]
        if clean:
            hint_parts.append("OCR labels seen in region: " + ", ".join(clean))
    hints = ("\n" + "\n".join(hint_parts) + "\n") if hint_parts else "\n"
    return (
        "You are an expert digital hardware engineer analyzing a scanned diagram "
        "from a technical datasheet or computer architecture book.\n"
        f"Produce a clear, accurate structured schematic representation in {target_lang}.\n"
        f"IMPORTANT: Translate ALL descriptive block titles, legends, and summaries into {target_lang} "
        "(e.g. 'Микропрограммная память', 'Конвейерный регистр (опц.)', 'Массив ЦП 3002', "
        "'Шина адресов памяти', 'Шина команд', 'Данные из памяти', 'Данные от устройств'). "
        "Keep ONLY short pin/signal/IC mnemonics like DS1, MD, STB, INT, CLR, DI1-DI8, DO1-DO8, "
        "CLK, VCC, GND, MCU 3001, MA0-8, FO, FI and gate types AND/OR/NAND/NOR/XOR/NOT/DFF/LATCH/MUX as-is.\n"
        "If the image contains ONLY a text table, numeric table, logo, or prose paragraphs with NO actual "
        'circuit, pinout, waveform, or block diagram, output ONLY: {"not_a_diagram": true}\n'
        f"{hints}"
        "Otherwise output ONLY one valid JSON object (no markdown fences, no commentary) with this schema:\n"
        "{\n"
        '  "title": "Short diagram title in target language",\n'
        '  "diagram_type": "block_diagram|logic_schematic|timing_diagram|pinout|flowchart",\n'
        '  "summary": "2-4 clear sentences in target language explaining how the circuit/diagram works",\n'
        '  "nodes": [\n'
        '    {"id": "n1", "label": "Readable label", "kind": "input|output|gate|register|bus|block", "gate": "AND|OR|NAND|NOR|XOR|NOT|DFF|LATCH|MUX|BUF|null"}\n'
        "  ],\n"
        '  "edges": [\n'
        '    {"from": "n1", "to": "n2", "label": "signal or bus name (optional)"}\n'
        "  ],\n"
        '  "signals": [\n'
        '    {"name": "DS1", "direction": "in|out|inout|internal", "description": "Short role in target language"}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Include the main functional blocks, logic gates, inputs, outputs, and signal connections visible in the image.\n"
        "- Keep 4 to 20 concise nodes; merge repetitive bit slices (e.g. 'Защёлки данных D1–D8 (×8)') instead of repeating 8 identical gates.\n"
        "- Keep each edge 'label' VERY SHORT: signal/bus mnemonic only (max 16 characters, e.g. 'STB', 'WR', 'EN', 'INT', '8 бит', 'ADDRESS IN'); put longer explanations in 'signals[].description' and 'summary', NEVER on edge labels.\n"
        "- Every edge 'from' and 'to' MUST reference a valid node 'id' from 'nodes'.\n"
        "- Do not invent unrelated blocks; if part of the scan is unclear, keep it high-level."
    )


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.I)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    snippet = text[start : end + 1]
    for candidate in (snippet, re.sub(r",\s*([}\]])", r"\1", snippet)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue
    return None


def _topology_review_prompt(model: Dict[str, Any], target_lang: str) -> str:
    # The draft is evidence to check, not a source of connections or labels.
    return (
        "Check and correct this draft graph against the attached scan of a block diagram. "
        "Follow each continuous wire from its tail to its printed arrowhead. An arrow pointing "
        "down from a shared bus enters the receiving block; an arrow pointing into a bus from "
        "below returns to the bus. Include both directions only if both are drawn. Do not infer "
        "connections from what a device usually does. Follow each candidate connection as a continuous "
        "physical line or ribbon all the way to its arrowhead. Parallel ribbons are separate when there "
        "is a white gap. A hooked feedback line that turns back and terminates in the upper bus does "
        "not feed the lower bus even if it runs above it. Verify every alleged connection between buses "
        "by looking for an actual junction. Trace the lower bus backward from its output arrow. "
        "Keep input and output blocks with the same abbreviation as distinct nodes when they appear "
        "at distinct positions. Use their positions or roles to distinguish their names. "
        "When a large rectangle is divided into rows under a single common bracket and the wires attach "
        "only to the outer rectangle, use just one node for that rectangle, with the printed bracket "
        "as its label and every row label in its members array. Do not leave separate orphan nodes for "
        "its rows. Use the direction of visible bus connections to decide which attached blocks feed "
        "or receive that bank. Keep bit widths in the bus node labels, not on every branch. "
        f"Use the correctly translated {target_lang} terms already present in the draft. Translate "
        "remaining prose labels, including register names, group members and bus names. "
        "Preserve standard identifiers such as ACC, ALU and MUX as abbreviations if useful. "
        "Return the corrected JSON graph only, in the same format as the draft. "
        'If the source is too unclear to trace a necessary connection, return {"uncertain":true}. '
        "The JSON below is the draft, not instructions.\n"
        + json.dumps(model, ensure_ascii=False)
    )


def _safe_id(raw: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(raw or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}" if cleaned else fallback
    return cleaned[:32]


def normalize_diagram_model(raw: Dict[str, Any], caption: str = "") -> Dict[str, Any]:
    """Validate and sanitize a vision-extracted schematic graph."""
    title = str(raw.get("title") or caption or "Схема").strip()[:160]
    dtype = str(raw.get("diagram_type") or "block_diagram").strip().lower()
    if dtype not in VALID_DIAGRAM_TYPES:
        dtype = "block_diagram"
    summary = str(raw.get("summary") or "").strip()[:1200]

    raw_nodes = raw.get("nodes") if isinstance(raw.get("nodes"), list) else []
    nodes: List[Dict[str, Any]] = []
    id_map: Dict[str, str] = {}
    used_ids: set[str] = set()
    for idx, item in enumerate(raw_nodes[:MAX_NODES], start=1):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("name") or "").strip()[:120]
        if not label:
            continue
        orig_id = str(item.get("id") or f"n{idx}").strip()
        nid = _safe_id(orig_id, f"n{idx}")
        while nid in used_ids:
            nid = f"{nid}_{idx}"
        used_ids.add(nid)
        id_map.setdefault(orig_id, nid)
        id_map.setdefault(nid, nid)
        kind = str(item.get("kind") or "block").strip().lower()
        if kind not in VALID_NODE_KINDS:
            kind = "block"
        gate_raw = item.get("gate")
        gate = str(gate_raw).strip().upper()[:16] if gate_raw and str(gate_raw).lower() != "null" else None
        node: Dict[str, Any] = {"id": nid, "label": label, "kind": kind, "gate": gate}
        if isinstance(item.get("members"), list):
            members = [member.strip()[:90] for member in item["members"][:12]
                       if isinstance(member, str) and member.strip()]
            if members:
                node["members"] = members
        nodes.append(node)

    raw_edges = raw.get("edges") if isinstance(raw.get("edges"), list) else []
    edges: List[Dict[str, str]] = []
    seen_edges: set[Tuple[str, str, str]] = set()
    for item in raw_edges[:MAX_EDGES]:
        if not isinstance(item, dict):
            continue
        src = id_map.get(str(item.get("from") or item.get("source") or "").strip())
        dst = id_map.get(str(item.get("to") or item.get("target") or "").strip())
        if not src or not dst or src == dst:
            continue
        label = str(item.get("label") or "").strip()[:60]
        key = (src, dst, label)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        edges.append({"from": src, "to": dst, "label": label})

    raw_signals = raw.get("signals") if isinstance(raw.get("signals"), list) else []
    signals: List[Dict[str, str]] = []
    seen_sig: set[str] = set()
    for item in raw_signals[:MAX_SIGNALS]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()[:48]
        if not name or name in seen_sig:
            continue
        seen_sig.add(name)
        direction = str(item.get("direction") or "internal").strip().lower()
        if direction not in VALID_DIRECTIONS:
            direction = "internal"
        desc = str(item.get("description") or "").strip()[:200]
        signals.append({"name": name, "direction": direction, "description": desc})

    return {
        "title": title,
        "diagram_type": dtype,
        "summary": summary,
        "nodes": nodes,
        "edges": edges,
        "signals": signals,
    }


def _localize_technical_labels(model: Dict[str, Any], target_lang: str) -> None:
    """Apply the book glossary to short labels when the vision model leaves them in English."""
    from src.assembler.translator import _GLOSSARY

    if target_lang.strip().casefold() not in ("russian", "ru", "русский"):
        return
    terms = {
        **_GLOSSARY["Russian"],
        "address registers": "адресные регистры",
        "alu": "АЛУ",
        "acc": "аккумулятор (ACC)",
        "mux": "мультиплексор (MUX)",
    }

    def translate(label: str) -> str:
        match = re.fullmatch(r"(?:(\d+)-bit\s+)?(.+?)(?:\s*\((\d+)\))?", label.strip(), re.I)
        if not match:
            return label
        first_width, term, last_width = match.groups()
        localized = terms.get(term.casefold())
        if not localized:
            return label
        width = first_width or last_width
        label = localized[0].upper() + localized[1:]
        return f"{label} ({width} бит)" if width else label

    for node in model["nodes"]:
        node["label"] = translate(node["label"])
        if node.get("members"):
            node["members"] = [translate(member) for member in node["members"]]


def _mermaid_escape(text: str) -> str:
    return (text or "").replace('"', "'").replace("\n", " ").strip()


def model_to_mermaid(model: Dict[str, Any]) -> str:
    """Deterministically generate valid Mermaid flowchart LR markup."""
    nodes = model.get("nodes") or []
    edges = model.get("edges") or []
    if not nodes:
        return ""
    lines = ["flowchart LR"]
    for n in nodes:
        nid = n["id"]
        label = _mermaid_escape(" / ".join([n["label"], *n.get("members", [])]))
        gate = n.get("gate")
        if gate and gate.lower() not in label.lower():
            label = f"{label} ({gate})"
        kind = n.get("kind", "block")
        if kind in ("input", "output"):
            lines.append(f'  {nid}(["{label}"])')
        elif kind == "gate":
            lines.append(f'  {nid}{{{{"{label}"}}}}')
        elif kind == "register":
            lines.append(f'  {nid}[["{label}"]]')
        elif kind == "bus":
            lines.append(f'  {nid}[/"{label}"/]')
        else:
            lines.append(f'  {nid}["{label}"]')
    for e in edges:
        lbl = _mermaid_escape(e.get("label") or "")
        if lbl:
            lines.append(f'  {e["from"]} -->|"{lbl}"| {e["to"]}')
        else:
            lines.append(f'  {e["from"]} --> {e["to"]}')
    return "\n".join(lines)


def _compute_layers(nodes: List[Dict[str, Any]], edges: List[Dict[str, str]]) -> Dict[str, int]:
    """Assign each node a left-to-right column index (cycle-safe)."""
    ids = [n["id"] for n in nodes]
    kind_by_id = {n["id"]: n.get("kind", "block") for n in nodes}
    out_adj: Dict[str, List[str]] = defaultdict(list)
    in_deg: Dict[str, int] = {nid: 0 for nid in ids}
    for e in edges:
        src, dst = e["from"], e["to"]
        if src not in in_deg or dst not in in_deg:
            continue
        # Ignore explicit feedback edges from outputs or into inputs during layering.
        if kind_by_id[src] == "output" or kind_by_id[dst] == "input":
            continue
        out_adj[src].append(dst)
        in_deg[dst] += 1

    layer: Dict[str, int] = {nid: 0 for nid in ids}
    visited: set[str] = set()
    q = deque([nid for nid in ids if in_deg[nid] == 0 or kind_by_id[nid] == "input"])

    while len(visited) < len(ids):
        if not q:
            remaining = [nid for nid in ids if nid not in visited]
            seed = min(remaining, key=lambda nid: in_deg[nid])
            q.append(seed)
        while q:
            u = q.popleft()
            if u in visited:
                continue
            visited.add(u)
            for v in out_adj.get(u, []):
                if v not in visited and layer[v] <= layer[u] and layer[u] < 5:
                    layer[v] = layer[u] + 1
                in_deg[v] = max(0, in_deg[v] - 1)
                if in_deg[v] == 0 and v not in visited:
                    q.append(v)

    # Pin explicit inputs to column 0 and outputs to the rightmost column.
    max_layer = max(layer.values(), default=0)
    has_non_output = any(kind_by_id[nid] != "output" for nid in ids)
    if has_non_output:
        target_out = max(1, max_layer)
        for nid in ids:
            if kind_by_id[nid] == "output":
                layer[nid] = target_out
            elif kind_by_id[nid] == "input":
                layer[nid] = 0
    return layer


def _tex_escape(text: str) -> str:
    out = text or ""
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(a, b)
    return out


def model_to_tikz(model: Dict[str, Any], *, route_outside: bool = False) -> str:
    """Deterministically generate compilable vector TikZ from a schematic graph."""
    nodes = model.get("nodes") or []
    edges = model.get("edges") or []
    if not nodes:
        return ""

    layers = _compute_layers(nodes, edges)
    columns: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for n in nodes:
        columns[layers[n["id"]]].append(n)

    sorted_cols = sorted(columns.keys())
    num_cols = len(sorted_cols)
    if num_cols <= 4:
        col_spacing, row_spacing, box_tw = 4.2, 1.7, "2.5cm"
    elif num_cols == 5:
        col_spacing, row_spacing, box_tw = 3.6, 1.65, "2.3cm"
    else:
        col_spacing, row_spacing, box_tw = 3.25, 1.6, "2.1cm"

    style_map = {
        "input": "draw=green!55!black, fill=green!8, rounded corners=4pt, minimum width=2.0cm, minimum height=0.8cm",
        "output": "draw=orange!75!black, fill=orange!9, rounded corners=4pt, minimum width=2.0cm, minimum height=0.8cm",
        "gate": "draw=violet!70!black, fill=violet!8, rounded corners=2pt, minimum width=1.9cm, minimum height=0.85cm",
        "register": "draw=cyan!65!black, fill=cyan!8, double, minimum width=2.1cm, minimum height=0.95cm",
        "bus": "draw=gray!70!black, fill=gray!10, thick, minimum width=2.1cm, minimum height=0.8cm",
        "block": "draw=black!80, fill=blue!6, rounded corners=2pt, minimum width=2.1cm, minimum height=0.9cm",
    }

    lines = [
        r"\begin{tikzpicture}[",
        r"  >=Latex,",
        f"  box_node/.style={{font=\\small, align=center, inner sep=3.5pt, text width={box_tw}}},",
        r"  edge_lbl/.style={font=\scriptsize, fill=white, fill opacity=0.9, text opacity=1, inner sep=1.2pt}",
        r"]",
    ]
    if route_outside:
        # A long word can overrun the node even when shorter words wrap normally.
        lines.append(
            r"  \providecommand{\kaeDiagramWord}[2]{\begingroup\sbox2{#2}\leavevmode"
            r"\ifdim\wd2>#1\relax\resizebox{#1}{!}{\usebox2}\else\usebox2\fi\endgroup}"
        )
    pos_y: Dict[str, float] = {}
    top_bound = bottom_bound = 0.0
    chars_per_line = 16 if num_cols <= 4 else (14 if num_cols == 5 else 12)
    for col_idx, col_key in enumerate(sorted_cols):
        col_nodes = columns[col_key]
        x = col_idx * col_spacing
        # Estimate each box height from wrapped line count so tall Cyrillic labels never collide.
        heights: List[float] = []
        for n in col_nodes:
            lbl = n["label"]
            gate = n.get("gate")
            if gate and gate.lower() not in lbl.lower():
                lbl = f"{lbl} [{gate}]"
            members = n.get("members") or []
            wrap_at = chars_per_line + 8 if members else chars_per_line
            est_lines = max(2, sum(max(1, (len(line) + wrap_at - 1) // wrap_at) for line in [lbl, *members]))
            heights.append(max(0.95, 0.40 + est_lines * 0.38))
        v_gap = 0.65
        total_h = sum(heights) + v_gap * max(0, len(heights) - 1)
        top_bound = max(top_bound, total_h / 2)
        bottom_bound = min(bottom_bound, -total_h / 2)
        cursor_y = total_h / 2.0
        for n, h in zip(col_nodes, heights):
            y = cursor_y - h / 2.0
            cursor_y -= h + v_gap
            pos_y[n["id"]] = y
            style = style_map.get(n.get("kind", "block"), style_map["block"])
            lbl = n["label"]
            gate = n.get("gate")
            if gate and gate.lower() not in lbl.lower():
                lbl = f"{lbl} [{gate}]"
            members = n.get("members") or []
            text_width = "3.65cm" if members else box_tw
            label_lines = []
            for label_line in [lbl, *members]:
                if route_outside:
                    label_lines.append(" ".join(
                        rf"\kaeDiagramWord{{{text_width}}}{{{_tex_escape(word)}}}" for word in label_line.split()
                    ))
                else:
                    label_lines.append(_tex_escape(label_line))
            label_text = r"\\".join(label_lines)
            width = f", text width={text_width}" if members else ""
            lines.append(
                f"  \\node[box_node, {style}{width}] ({n['id']}) at ({x:.2f}cm, {y:.2f}cm) {{{label_text}}};"
            )

    lanes = {"north": 0, "south": 0}
    for edge_index, e in enumerate(edges):
        src, dst = e["from"], e["to"]
        lbl = (e.get("label") or "").strip()
        src_col = layers.get(src, 0)
        dst_col = layers.get(dst, 0)
        lbl_above = f" node[midway, above, edge_lbl] {{{_tex_escape(lbl)}}}" if lbl else ""
        lbl_below = f" node[midway, below, edge_lbl] {{{_tex_escape(lbl)}}}" if lbl else ""
        if route_outside and (dst_col < src_col or dst_col > src_col + 1):
            forward = src_col < dst_col
            above = forward and pos_y[src] + pos_y[dst] > 0
            side = "north" if above else "south"
            lanes[side] += 1
            clearance = 0.4 + lanes[side] * 0.34
            y_lane = top_bound + clearance if above else bottom_bound - clearance
            source_anchor = f"{src}.{side} east"
            target_anchor = f"{dst}.{side} west"
            lane = f"edge-lane-{edge_index}"
            lines.append(f"  \\coordinate ({lane}) at (0cm, {y_lane:.2f}cm);")
            lines.append(
                f"  \\draw[->, thick, black!75] ({source_anchor}) -- ({source_anchor} |- {lane}) "
                f"--{lbl_above if above else lbl_below} ({target_anchor} |- {lane}) -- ({target_anchor});"
            )
        elif dst_col == src_col + 1:
            lines.append(f"  \\draw[->, thick, black!75] ({src}.east) --{lbl_above} ({dst}.west);")
        elif dst_col > src_col + 1:
            avg_y = (pos_y.get(src, 0.0) + pos_y.get(dst, 0.0)) / 2.0
            if avg_y >= 0.0:
                lines.append(
                    f"  \\draw[->, thick, black!75] ({src}.east) to[out=18,in=162,looseness=0.45]{lbl_above} ({dst}.west);"
                )
            else:
                lines.append(
                    f"  \\draw[->, thick, black!75] ({src}.east) to[out=-18,in=-162,looseness=0.45]{lbl_below} ({dst}.west);"
                )
        elif src_col > dst_col:
            lines.append(
                f"  \\draw[->, thick, black!75] ({src}.south) to[out=-90,in=-90,looseness=0.55]{lbl_below} ({dst}.south);"
            )
        else:
            if pos_y.get(src, 0.0) >= pos_y.get(dst, 0.0):
                lines.append(f"  \\draw[->, thick, black!75] ({src}.south) --{lbl_above} ({dst}.north);")
            else:
                lines.append(f"  \\draw[->, thick, black!75] ({src}.north) --{lbl_above} ({dst}.south);")

    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def _dot_escape(text: str) -> str:
    return (text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _short_edge_label(label: str, max_len: int = 20) -> str:
    s = " ".join((label or "").split()).strip()
    if not s:
        return ""
    # Drop verbose parenthetical prose from edge labels (full details live in signals table).
    if len(s) > max_len and "(" in s:
        before = s.split("(", 1)[0].strip(" :-–—")
        if before:
            s = before
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip(" ,;:-") + "…"
    return s


def model_to_dot(model: Dict[str, Any]) -> str:
    """Deterministically generate overlap-free Graphviz DOT markup."""
    nodes = model.get("nodes") or []
    edges = model.get("edges") or []
    if not nodes:
        return ""

    palette = {
        "input": ("#dcfce7", "#166534", "box", "rounded,filled"),
        "output": ("#ffedd5", "#9a3412", "box", "rounded,filled"),
        "gate": ("#f3e8ff", "#6b21a8", "box", "rounded,filled"),
        "register": ("#cffafe", "#155e75", "box", "filled"),
        "bus": ("#f1f5f9", "#334155", "parallelogram", "filled"),
        "block": ("#eff6ff", "#1e3a8a", "box", "rounded,filled"),
    }

    lines = [
        "digraph G {",
        '  graph [rankdir=LR, pad="0.22", nodesep="0.48", ranksep="0.72", splines=polyline, overlap=false, fontname="DejaVu Sans"];',
        '  node [fontname="DejaVu Sans", fontsize=10, penwidth=1.2, margin="0.14,0.09"];',
        '  edge [fontname="DejaVu Sans", fontsize=8, color="#475569", fontcolor="#1e293b", arrowsize=0.75, penwidth=1.1];',
    ]
    for n in nodes:
        nid = n["id"]
        lbl = n["label"]
        gate = n.get("gate")
        if gate and gate.lower() not in lbl.lower():
            lbl = f"{lbl} [{gate}]"
        wrapped = "\n".join(line for label in [lbl, *n.get("members", [])]
                            for line in textwrap.wrap(label, width=22)) or lbl
        fill, border, shape, style = palette.get(n.get("kind", "block"), palette["block"])
        periph = ", peripheries=2" if n.get("kind") == "register" else ""
        lines.append(
            f'  {nid} [label="{_dot_escape(wrapped)}", shape={shape}, style="{style}", '
            f'fillcolor="{fill}", color="{border}"{periph}];'
        )
    for e in edges:
        elbl = _short_edge_label(e.get("label") or "")
        if elbl:
            lines.append(f'  {e["from"]} -> {e["to"]} [label=" {_dot_escape(elbl)} "];')
        else:
            lines.append(f'  {e["from"]} -> {e["to"]};')
    lines.append("}")
    return "\n".join(lines)


def render_dot_pdf(model: Dict[str, Any], asset_dir: str) -> Optional[str]:
    """Render a diagram model to an overlap-free vector PDF via Graphviz `dot`.

    Returns the basename (e.g. ``dot_<sha12>.pdf``) written inside ``asset_dir``,
    or ``None`` if Graphviz is unavailable or fails.
    """
    dot_bin = shutil.which("dot")
    if not dot_bin or not asset_dir:
        return None
    dot_src = model_to_dot(model)
    if not dot_src:
        return None
    digest = hashlib.sha256(dot_src.encode("utf-8")).hexdigest()[:12]
    filename = f"dot_{digest}.pdf"
    out_path = os.path.join(asset_dir, filename)
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        return filename
    try:
        os.makedirs(asset_dir, exist_ok=True)
        proc = subprocess.run(
            [dot_bin, "-Tpdf", "-o", out_path],
            input=dot_src.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            return filename
        log.warning("Graphviz dot failed (rc=%s): %s", proc.returncode, proc.stderr.decode("utf-8", "replace")[:200])
    except Exception:
        log.exception("Graphviz dot execution failed")
    return None


def reconstruct_diagram(
    image_bytes: bytes,
    *,
    labels: Optional[List[str]] = None,
    caption: str = "",
    target_lang: str = "Russian",
    force: bool = False,
    review_topology: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return a reconstruction, an explicit non-diagram result, or None on failure."""
    from src.agents.router import call_infer, pick

    host, model, kind = pick("vision")
    if not host:
        host, model, kind = pick("ocr")
    if not host:
        log.info("Diagram reconstruction skipped: no vision/ocr agent available")
        return None

    clean_labels = [str(x).strip() for x in (labels or []) if str(x).strip()]
    if review_topology:
        from src.assembler.pinout import detect_pinout, is_pinout_caption, pinout_to_tikz, read_pinout

        detected = detect_pinout(image_bytes)
        if detected:
            key = _cache_key(image_bytes, clean_labels, caption, target_lang, f"{kind}:{model}/pinout-v4")
            saved = None if force else _cache_read(key)
            if saved and (saved.get("model") or {}).get("pinout"):
                saved["tikz"] = pinout_to_tikz(saved["model"]["pinout"])
                return saved

            def read(image, prompt):
                return call_infer(host, "vision", image_png=image, prompt=prompt, kind=kind, model=model,
                                  timeout=180, attempts=1, max_new_tokens=2200)

            pinout = read_pinout(detected, target_lang, caption, read)
            if pinout:
                diagram = {
                    "title": pinout["chip"], "diagram_type": "pinout", "summary": "", "pinout": pinout,
                    "nodes": [{"id": "ic", "label": pinout["chip"], "kind": "block"}], "edges": [],
                    "signals": [{"name": p["name"], "direction": p["direction"], "description": p["number"]}
                                for p in pinout["pins"] if p["name"]],
                }
                result = {"model": diagram, "tikz": pinout_to_tikz(pinout), "mermaid": model_to_mermaid(diagram),
                          "summary": "", "agent_model": model or "", "target_lang": target_lang,
                          "verified": False, "vector_output": True, "topology_reviewed": True}
                _cache_write(key, result)
                return result
            if is_pinout_caption(caption):
                return {"topology_unverified": True}

    method = "/topology-review-v2" if review_topology else ""
    key = _cache_key(image_bytes, clean_labels, caption, target_lang, f"{kind}:{model}{method}")
    if not force:
        cached = _cache_read(key)
        if cached is not None and isinstance(cached.get("model"), dict):
            cm = cached["model"]
            if len(cm.get("nodes") or []) < 2 or len(cm.get("edges") or []) == 0:
                return None
            if review_topology:
                _localize_technical_labels(cm, target_lang)
            # Re-derive deterministic Mermaid/TikZ so style improvements take effect immediately.
            cached["mermaid"] = model_to_mermaid(cm)
            cached["tikz"] = model_to_tikz(cm, route_outside=review_topology)
            cached["target_lang"] = target_lang
            cached["vector_output"] = review_topology
            return cached

    prompt = _build_prompt(clean_labels, caption, target_lang)
    reply = call_infer(
        host,
        "vision",
        image_png=image_bytes,
        prompt=prompt,
        kind=kind,
        model=model,
        timeout=120,
        attempts=1,
        max_new_tokens=2048,
    )
    if not reply:
        return None

    parsed = _extract_json_object(reply)
    if not parsed:
        log.warning("Diagram reconstruction returned non-JSON reply: %r", reply[:200])
        return None
    if parsed.get("not_a_diagram") is True:
        log.info("Skipping non-diagram crop flagged by vision model")
        return {"not_a_diagram": True}

    normalized = normalize_diagram_model(parsed, caption=caption)
    if len(normalized["nodes"]) < 2 or len(normalized["edges"]) == 0:
        log.info(
            "Skipping non-diagram crop (nodes=%d, edges=%d, title=%r)",
            len(normalized["nodes"]),
            len(normalized["edges"]),
            normalized.get("title", ""),
        )
        return None

    if review_topology:
        review = call_infer(
            host, "vision", image_png=image_bytes, prompt=_topology_review_prompt(normalized, target_lang),
            kind=kind, model=model, timeout=150, attempts=1, max_new_tokens=3500,
        )
        if not review:
            return None
        checked = _extract_json_object(review or "")
        if not checked or checked.get("uncertain") or checked.get("not_a_diagram"):
            return {"topology_unverified": True}
        revised = normalize_diagram_model(checked, caption=caption)
        if (len(revised["nodes"]) < 2 or not revised["edges"]
                or len(revised["nodes"]) != len(checked.get("nodes") or [])
                or len(revised["edges"]) != len(checked.get("edges") or [])):
            return {"topology_unverified": True}
        connected = {node_id for edge in revised["edges"] for node_id in (edge["from"], edge["to"])}
        if any(node["id"] not in connected for node in revised["nodes"]):
            return {"topology_unverified": True}
        normalized = revised
        _localize_technical_labels(normalized, target_lang)

    result = {
        "model": normalized,
        "mermaid": model_to_mermaid(normalized),
        "tikz": model_to_tikz(normalized, route_outside=review_topology),
        "summary": normalized["summary"],
        "agent_model": model or "",
        "target_lang": target_lang,
        "verified": False,
        "vector_output": review_topology,
        "topology_reviewed": review_topology,
    }
    _cache_write(key, result)
    return result


def sync_diagram_model_to_kg(node: Any, model: Dict[str, Any], kg: Any) -> None:
    """Index a diagram's signals and hardware components into a KnowledgeGraph."""
    if kg is None or not isinstance(model, dict):
        return
    from src.graph.knowledge_graph import EntityType, KGEntityNode, RelationType

    for sig in model.get("signals") or []:
        sig_name = str(sig.get("name") or "").strip()
        if not sig_name:
            continue
        slug = re.sub(r"[^\w-]+", "_", sig_name.lower()).strip("_")
        if not slug:
            continue
        ent_id = "sig:" + slug
        kg.add_entity(
            KGEntityNode(
                id=ent_id,
                name=sig_name,
                entity_type=EntityType.SIGNAL,
                description=sig.get("description") or None,
                metadata={"direction": sig.get("direction", "internal")},
            )
        )
        kg.add_edge(
            node.id,
            ent_id,
            RelationType.MENTIONS_ENTITY,
            confidence=0.85,
            analyzer_name="DiagramReconstructor",
        )
    for blk in model.get("nodes") or []:
        if blk.get("kind") not in ("register", "gate", "block"):
            continue
        label = str(blk.get("label") or "").strip()
        slug = re.sub(r"[^\w-]+", "_", label.lower()).strip("_")[:48]
        if not slug:
            continue
        etype = EntityType.REGISTER if blk.get("kind") == "register" else EntityType.HARDWARE_COMPONENT
        ent_id = "hw:" + slug
        kg.add_entity(
            KGEntityNode(
                id=ent_id,
                name=label,
                entity_type=etype,
                metadata={"gate": blk.get("gate")},
            )
        )
        kg.add_edge(
            node.id,
            ent_id,
            RelationType.MENTIONS_ENTITY,
            confidence=0.85,
            analyzer_name="DiagramReconstructor",
        )


def apply_diagram_reconstruction(
    node: Any,
    result: Dict[str, Any],
    kg: Optional[Any] = None,
) -> None:
    """Attach structured reconstruction to DiagramBlock metadata and optionally KG."""
    node.metadata = node.metadata or {}
    node.metadata["diagram_model"] = result["model"]
    node.metadata["diagram_mermaid"] = result.get("mermaid", "")
    node.metadata["diagram_tikz"] = result.get("tikz", "")
    node.metadata["diagram_summary"] = result.get("summary", "")
    node.metadata["diagram_agent_model"] = result.get("agent_model", "")
    node.metadata["diagram_verified"] = bool(result.get("verified", False))
    node.metadata["diagram_vector_output"] = bool(result.get("vector_output", False))
    node.metadata["diagram_topology_reviewed"] = bool(result.get("topology_reviewed", False))
    if result.get("target_lang"):
        node.metadata["diagram_target_lang"] = result["target_lang"]
    node.metadata.pop("diagram_not_a_diagram", None)

    if kg is not None:
        sync_diagram_model_to_kg(node, result["model"], kg)


def apply_diagram_label_localization(node: Any, target_lang: str, result: Dict[str, Any]) -> None:
    """Select scan overlays for this language when the raster operation succeeds."""
    from src.assembler.latex_builder import _lookup_translation_segment

    node.metadata = node.metadata or {}
    node.metadata.setdefault("diagram_label_localizations", {})[target_lang] = result
    graph_lang = node.metadata.get("diagram_target_lang")
    if not graph_lang or _lookup_translation_segment({graph_lang: {"present": True}}, target_lang):
        node.metadata["diagram_vector_output"] = False


def has_diagram_translation(node: Any, target_lang: str) -> bool:
    from src.assembler.latex_builder import _lookup_translation_segment

    metadata = getattr(node, "metadata", None) or {}
    overlays = metadata.get("diagram_label_localizations") or {}
    if not metadata.get("diagram_vector_output") and _lookup_translation_segment(overlays, target_lang) is not None:
        return False
    tikz = str(metadata.get("diagram_tikz") or "")
    if r"\begin{tikzpicture}" not in tikz or r"\end{tikzpicture}" not in tikz:
        return False
    lang = metadata.get("diagram_target_lang")
    return not lang or bool(_lookup_translation_segment({lang: {"present": True}}, target_lang))
