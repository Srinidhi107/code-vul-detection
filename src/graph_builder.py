"""Convert parsed Joern DOT graphs into PyTorch Geometric `Data` objects.

Exact tensor layout on every `Data` object:
- `x`:          FloatTensor [N, 33]
    [0:17]  -> 17-dim one-hot node type
    [17:27] -> 10 node code token IDs (from train-only vocab.json)
    [27:33] -> 6 binary security / syntax flags
- `edge_index`: LongTensor  [2, E]   (bidirectional: original + reverse edges)
- `edge_attr`:  LongTensor  [E]      (0..4 forward, 5..9 reverse)
- `graph_vec`:  FloatTensor [1, 32]  (non-zero structural/security graph stats)
- `seq_tokens`: LongTensor  [1, max_seq_len] (Head+Tail token IDs)
- `code_vec`:   FloatTensor [1, 32]  (non-zero lexical/security code stats)
- `y`:          LongTensor  [1]
- `func_id`:    str
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from src.dot_parser import DotEdge, DotNode, ParsedDotGraph
from src.features import (
    CODE_VEC_DIM,
    GRAPH_VEC_DIM,
    NUM_EDGE_TYPES,
    NUM_FORWARD_EDGE_TYPES,
    NUM_NODE_TYPES,
    NUM_SEC_FLAGS,
    compute_node_security_flags,
    extract_code_vec,
    extract_graph_vec,
    map_edge_type_id,
    map_node_type_id,
)
from src.tokenizer import encode_head_tail, encode_node_tokens, tokenize_c_code

NODE_TOK_LEN = 10
NODE_FEAT_DIM = NUM_NODE_TYPES + NODE_TOK_LEN + NUM_SEC_FLAGS  # 17 + 10 + 6 = 33
assert NODE_FEAT_DIM == 33


def build_pyg_data(
    parsed: ParsedDotGraph,
    code: str,
    vocab: Dict[str, int],
    label: int = 0,
    func_id: str = "func_000000",
    max_seq_len: int = 512,
    max_nodes: int = 1500,
) -> Tuple[Optional[Data], Dict[str, float]]:
    """Build a single PyG `Data` object from a parsed DOT graph and raw C/C++ code."""
    if not parsed.nodes:
        return None, {"num_nodes": 0, "num_edges": 0, "unknown_ratio": 1.0}

    # Deterministic node ordering (bounded by max_nodes)
    node_items = list(parsed.nodes.items())[:max_nodes]
    nid_to_idx: Dict[str, int] = {nid: idx for idx, (nid, _) in enumerate(node_items)}
    n_nodes = len(node_items)

    x_np = np.zeros((n_nodes, NODE_FEAT_DIM), dtype=np.float32)
    node_type_ids: List[int] = []
    node_flags_all: List[List[float]] = []
    unknown_count = 0

    for idx, (_, node) in enumerate(node_items):
        nt_id = map_node_type_id(node.node_type)
        if nt_id == NUM_NODE_TYPES - 1:  # UNKNOWN
            unknown_count += 1
        node_type_ids.append(nt_id)

        # [0:17] one-hot node type
        x_np[idx, nt_id] = 1.0

        # [17:27] 10 node code token IDs (stored numerically in x; embedded via nn.Embedding in GT)
        tok_text = f"{node.name} {node.code}".strip() if node.code else node.name
        tok_ids = encode_node_tokens(tok_text, vocab, length=NODE_TOK_LEN)
        x_np[idx, NUM_NODE_TYPES : NUM_NODE_TYPES + NODE_TOK_LEN] = np.asarray(tok_ids, dtype=np.float32)

        # [27:33] 6 binary security / syntax flags
        flags = compute_node_security_flags(node)
        node_flags_all.append(flags)
        x_np[idx, NUM_NODE_TYPES + NODE_TOK_LEN : NODE_FEAT_DIM] = np.asarray(flags, dtype=np.float32)

    # Bidirectional edges with deduplication of (u, v, edge_type)
    seen_edges = set()
    src_list: List[int] = []
    dst_list: List[int] = []
    etype_list: List[int] = []
    forward_etypes: List[int] = []

    for edge in parsed.edges:
        u = nid_to_idx.get(edge.src)
        v = nid_to_idx.get(edge.dst)
        if u is None or v is None:
            continue
        fwd_t = map_edge_type_id(edge.edge_type)
        rev_t = fwd_t + NUM_FORWARD_EDGE_TYPES

        forward_etypes.append(fwd_t)
        if (u, v, fwd_t) not in seen_edges:
            seen_edges.add((u, v, fwd_t))
            src_list.append(u)
            dst_list.append(v)
            etype_list.append(fwd_t)
        if u != v and (v, u, rev_t) not in seen_edges:
            seen_edges.add((v, u, rev_t))
            src_list.append(v)
            dst_list.append(u)
            etype_list.append(rev_t)

    # Guarantee at least self-loops on isolated graphs so message passing never produces NaNs
    if not src_list:
        for i in range(n_nodes):
            src_list.append(i)
            dst_list.append(i)
            etype_list.append(0)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(etype_list, dtype=torch.long)

    graph_vec_np = extract_graph_vec(parsed, node_type_ids, node_flags_all, forward_etypes, code=code)
    code_vec_np = extract_code_vec(code)
    seq_ids = encode_head_tail(code, vocab, max_seq_len=max_seq_len, add_special=False)

    data = Data(
        x=torch.from_numpy(x_np),
        edge_index=edge_index,
        edge_attr=edge_attr,
        graph_vec=torch.from_numpy(graph_vec_np).view(1, GRAPH_VEC_DIM),
        seq_tokens=torch.tensor(seq_ids, dtype=torch.long).view(1, max_seq_len),
        code_vec=torch.from_numpy(code_vec_np).view(1, CODE_VEC_DIM),
        y=torch.tensor([int(label)], dtype=torch.long),
        func_id=str(func_id),
    )

    stats = {
        "num_nodes": n_nodes,
        "num_edges": len(src_list),
        "num_forward_edges": len(forward_etypes),
        "unknown_ratio": unknown_count / max(n_nodes, 1),
    }
    return data, stats


def build_fallback_syntax_graph(
    code: str,
    vocab: Dict[str, int],
    func_id: str = "demo_000000",
    max_seq_len: int = 512,
    max_nodes: int = 256,
) -> Data:
    """Lightweight line-level fallback graph for LOCAL CPU DEMO when Joern is absent.

    NOT used in Colab training (Colab always uses real Joern CPGs).
    """
    lines = [ln.strip() for ln in (code or "").splitlines() if ln.strip()][:max_nodes]
    if not lines:
        lines = ["void empty() {}"]

    nodes: Dict[str, DotNode] = {}
    edges: List[DotEdge] = []
    for i, ln in enumerate(lines):
        nid = str(i)
        low = ln.lower()
        if i == 0 and "(" in ln and ")" in ln:
            ntype = "METHOD"
        elif low.startswith(("if", "for", "while", "switch", "case", "else")):
            ntype = "CONTROL_STRUCTURE"
        elif low.startswith("return"):
            ntype = "RETURN"
        elif "(" in ln and ")" in ln:
            ntype = "CALL"
        elif ln in ("{", "}"):
            ntype = "BLOCK"
        else:
            ntype = "IDENTIFIER"
        nodes[nid] = DotNode(node_id=nid, node_type=ntype, code=ln, line_number=i + 1)
        if i > 0:
            edges.append(DotEdge(src=str(i - 1), dst=nid, edge_type="CFG"))
            edges.append(DotEdge(src="0", dst=nid, edge_type="AST"))

    parsed = ParsedDotGraph(nodes=nodes, edges=edges)
    data, _ = build_pyg_data(
        parsed=parsed,
        code=code,
        vocab=vocab,
        label=0,
        func_id=func_id,
        max_seq_len=max_seq_len,
        max_nodes=max_nodes,
    )
    assert data is not None
    return data
