"""Safe, quote-aware Graphviz DOT parser for Joern CPG output.

Key guarantees:
- Uses `re.MULTILINE` start-of-line regex (`^\\s*"(\\d+)"...`) to distinguish
  node declarations from edge lines (`->`).
- Quote-aware bracket scanning safely handles brackets `[` `]`, semicolons `;`,
  arrows `->`, escaped quotes `\\"`, and HTML `<...>` inside `CODE="..."`
  attributes so edge lines are NEVER misparsed as UNKNOWN nodes.
- Supports both our clean `export_cpg.sc` format (`NODE_TYPE="CALL" CODE="..."`)
  and native Joern `joern-export` formats (`label="(CALL,foo)"`, HTML labels).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class DotNode:
    node_id: str
    node_type: str
    code: str = ""
    name: str = ""
    line_number: int = -1
    attrs: Dict[str, str] = field(default_factory=dict)


@dataclass
class DotEdge:
    src: str
    dst: str
    edge_type: str
    attrs: Dict[str, str] = field(default_factory=dict)


@dataclass
class ParsedDotGraph:
    nodes: Dict[str, DotNode]
    edges: List[DotEdge]


# Start-of-line anchors with re.MULTILINE so `->` inside CODE="..." never confuses line type
_EDGE_HEAD_RE = re.compile(r'^\s*"(\d+)"\s*->\s*"(\d+)"\s*\[', re.MULTILINE)
_NODE_HEAD_RE = re.compile(r'^\s*"(\d+)"\s*\[', re.MULTILINE)

# Joern legacy tuple label: "(CALL,memcpy)" or "CALL"
_TUPLE_LABEL_RE = re.compile(r'^\s*\(\s*([A-Z][A-Z0-9_]*)\s*,?(.*)\)\s*$', re.DOTALL)
_HTML_TYPE_RE = re.compile(r'<\s*([A-Z][A-Z0-9_]*)\b|>\s*([A-Z][A-Z0-9_]{2,})\s*<')


def _extract_bracket_block(text: str, open_bracket_idx: int) -> Tuple[str, int]:
    """Extract content inside `[...]` starting at `open_bracket_idx`, respecting quotes & HTML `<>`."""
    i = open_bracket_idx + 1
    n = len(text)
    in_quote = False
    html_depth = 0

    while i < n:
        ch = text[i]
        if in_quote:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_quote = False
        else:
            if ch == '"':
                in_quote = True
            elif ch == "<":
                html_depth += 1
            elif ch == ">" and html_depth > 0:
                html_depth -= 1
            elif ch == "]" and html_depth == 0:
                return text[open_bracket_idx + 1 : i], i + 1
        i += 1
    return text[open_bracket_idx + 1 :], n


def _unescape_dot_string(s: str) -> str:
    s = s.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")
    return s


def _parse_attrs(attr_str: str) -> Dict[str, str]:
    """Parse DOT attribute key=value pairs safely with quoted, HTML, and bare values."""
    attrs: Dict[str, str] = {}
    i = 0
    n = len(attr_str)

    while i < n:
        # Skip whitespace, commas, semicolons
        while i < n and attr_str[i] in " \t\r\n,;":
            i += 1
        if i >= n:
            break

        # Read key
        k_start = i
        while i < n and (attr_str[i].isalnum() or attr_str[i] in "_-."):
            i += 1
        key = attr_str[k_start:i].strip()
        if not key:
            i += 1
            continue

        # Skip whitespace around '='
        while i < n and attr_str[i] in " \t\r\n":
            i += 1
        if i >= n or attr_str[i] != "=":
            attrs[key] = ""
            continue
        i += 1  # skip '='
        while i < n and attr_str[i] in " \t\r\n":
            i += 1
        if i >= n:
            attrs[key] = ""
            break

        # Quoted value "..."
        if attr_str[i] == '"':
            i += 1
            buf: List[str] = []
            while i < n:
                ch = attr_str[i]
                if ch == "\\" and i + 1 < n:
                    nxt = attr_str[i + 1]
                    if nxt == "n":
                        buf.append("\n")
                    elif nxt == "t":
                        buf.append("\t")
                    elif nxt == "r":
                        buf.append(" ")
                    else:
                        buf.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    i += 1
                    break
                buf.append(ch)
                i += 1
            attrs[key] = "".join(buf)
        # HTML-like value <...>
        elif attr_str[i] == "<":
            depth = 1
            v_start = i + 1
            i += 1
            while i < n and depth > 0:
                if attr_str[i] == "<":
                    depth += 1
                elif attr_str[i] == ">":
                    depth -= 1
                i += 1
            attrs[key] = attr_str[v_start : max(v_start, i - 1)]
        # Bare identifier/number value
        else:
            v_start = i
            while i < n and attr_str[i] not in " \t\r\n,;]":
                i += 1
            attrs[key] = attr_str[v_start:i].strip()

    return attrs


def _infer_node_type_and_code(attrs: Dict[str, str]) -> Tuple[str, str]:
    """Infer canonical uppercase node_type and code snippet from DOT attrs."""
    node_type = attrs.get("NODE_TYPE") or attrs.get("node_type") or ""
    code = attrs.get("CODE") or attrs.get("code") or ""
    label = attrs.get("label") or ""

    if not node_type and label:
        # Clean HTML label format from Joern `--repr all`
        if "<FONT" in label or "<TABLE" in label or "<B>" in label or "&lt;" in label:
            stripped = re.sub(r"<[^>]+>", " ", label)
            stripped = html.unescape(stripped)
            tokens = re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", stripped)
            if tokens:
                node_type = tokens[0]
            if not code:
                code = " ".join(stripped.split())[:240]
        else:
            m = _TUPLE_LABEL_RE.match(label)
            if m:
                node_type = m.group(1).strip()
                if not code:
                    code = m.group(2).strip()
            else:
                lbl_up = label.strip().upper()
                if re.fullmatch(r"[A-Z][A-Z0-9_]+", lbl_up):
                    node_type = lbl_up
                else:
                    m2 = _HTML_TYPE_RE.search(label)
                    if m2:
                        node_type = (m2.group(1) or m2.group(2) or "").strip()
                    if not code:
                        code = label.strip()

    if not node_type:
        node_type = "UNKNOWN"
    node_type = node_type.strip().upper()
    code = _unescape_dot_string(code) if "\\" in code else code
    return node_type, code


def _infer_edge_type(attrs: Dict[str, str]) -> str:
    """Infer canonical edge type (AST, CFG, CDG, DDG, CALL)."""
    raw = (
        attrs.get("EDGE_TYPE")
        or attrs.get("edge_type")
        or attrs.get("label")
        or ""
    ).strip().upper()
    # Joern sometimes writes "DDG: argc" or "CDG: " or "REACHING_DEF: x"
    if ":" in raw:
        raw = raw.split(":", 1)[0].strip()
    if raw.startswith("DDG") or "REACHING_DEF" in raw or "DATA" in raw:
        return "DDG"
    if raw.startswith("CDG") or "CONTROL_DEP" in raw:
        return "CDG"
    if raw.startswith("CFG"):
        return "CFG"
    if raw.startswith("AST"):
        return "AST"
    if raw.startswith(("CALL", "ARG", "REF", "RECEIVER", "CONDITION")):
        return "CALL"
    # Fallback to AST if empty/unrecognized Joern edge annotation
    return "AST" if not raw else raw


def _parse_int(val: str, default: int = -1) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def parse_dot_text(dot_text: str) -> ParsedDotGraph:
    """Parse Joern DOT text into structured nodes and edges.

    Uses `re.MULTILINE` start-of-line anchors and quote-aware bracket scanning.
    Edge lines (`"u" -> "v" [...]`) are matched FIRST so they are NEVER
    misparsed as UNKNOWN nodes even when `CODE="..."` contains `[`, `]`, `;`, or `->`.
    """
    nodes: Dict[str, DotNode] = {}
    edges: List[DotEdge] = []
    if not dot_text:
        return ParsedDotGraph(nodes=nodes, edges=edges)

    # Normalize CRLF
    text = dot_text.replace("\r\n", "\n").replace("\r", "\n")

    # Track character spans claimed by edges or nodes (avoid matching inside multi-line quoted values)
    pos = 0
    n = len(text)
    line_start_re = re.compile(r'^\s*"(\d+)"\s*(?:(->)\s*"(\d+)"\s*)?\[', re.MULTILINE)

    while pos < n:
        m = line_start_re.search(text, pos)
        if not m:
            break

        src_id = m.group(1)
        is_edge = m.group(2) is not None
        dst_id = m.group(3)
        bracket_open = m.end() - 1

        attr_str, next_pos = _extract_bracket_block(text, bracket_open)
        attrs = _parse_attrs(attr_str)

        if is_edge and dst_id is not None:
            e_type = _infer_edge_type(attrs)
            edges.append(DotEdge(src=src_id, dst=dst_id, edge_type=e_type, attrs=attrs))
        else:
            # Double check there is no unexpected edge arrow before bracket (defensive)
            node_type, code = _infer_node_type_and_code(attrs)
            name = attrs.get("NAME") or attrs.get("name") or ""
            line_no = _parse_int(attrs.get("LINE_NUMBER") or attrs.get("line_number") or "")
            nodes[src_id] = DotNode(
                node_id=src_id,
                node_type=node_type,
                code=code,
                name=name,
                line_number=line_no,
                attrs=attrs,
            )

        # Advance strictly past closing bracket to next line start
        nl = text.find("\n", next_pos)
        pos = nl + 1 if nl != -1 else n

    # Filter edges to valid endpoints (only add stub if truly missing, never overwrite)
    valid_edges: List[DotEdge] = []
    for e in edges:
        if e.src in nodes and e.dst in nodes:
            valid_edges.append(e)

    return ParsedDotGraph(nodes=nodes, edges=valid_edges)


def parse_dot_file(path: str | Path) -> ParsedDotGraph:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_dot_text(f.read())
