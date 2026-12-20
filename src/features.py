"""Feature definitions & extractors for CPG nodes, edges, graph_vec (32), and code_vec (32).

Exact dimensions:
- Node feature vector `x`: [N, 33]
    [0:17]  -> 17-dim one-hot node type
    [17:27] -> 10 node code token IDs (train-only vocab; embedded inside Graph Transformer)
    [27:33] -> 6 binary security / syntax flags
- Edge types: 5 forward (AST, CFG, CDG, DDG, CALL) + 5 reverse = 10
- `graph_vec`: [1, 32] non-zero structural + security graph statistics
- `code_vec`:  [1, 32] non-zero lexical + vulnerability-pattern features
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.dot_parser import DotEdge, DotNode, ParsedDotGraph
from src.tokenizer import strip_comments

# ------------------------------------------------------------------------------
# 17 canonical Joern CPG node types
# ------------------------------------------------------------------------------
NODE_TYPES: List[str] = [
    "METHOD",               # 0
    "METHOD_PARAMETER_IN",  # 1
    "METHOD_RETURN",        # 2
    "BLOCK",                # 3
    "CALL",                 # 4
    "IDENTIFIER",           # 5
    "LITERAL",              # 6
    "LOCAL",                # 7
    "CONTROL_STRUCTURE",    # 8
    "RETURN",               # 9
    "TYPE_DECL",            # 10
    "FIELD_IDENTIFIER",     # 11
    "JUMP_TARGET",          # 12
    "MEMBER",               # 13
    "PARAM",                # 14 (alias: METHOD_PARAMETER_OUT)
    "MODIFIER",             # 15 (alias: ANNOTATION, NAMESPACE_BLOCK, FILE)
    "UNKNOWN",              # 16
]
NODE_TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(NODE_TYPES)}
NODE_TYPE_ALIASES: Dict[str, str] = {
    "METHOD_PARAMETER_OUT": "PARAM",
    "ANNOTATION": "MODIFIER",
    "ANNOTATION_LITERAL": "LITERAL",
    "ANNOTATION_PARAMETER": "PARAM",
    "NAMESPACE_BLOCK": "MODIFIER",
    "FILE": "MODIFIER",
    "TYPE_REF": "TYPE_DECL",
    "METHOD_REF": "CALL",
    "UNKNOWN_NODE": "UNKNOWN",
}
NUM_NODE_TYPES = len(NODE_TYPES)  # 17

# ------------------------------------------------------------------------------
# 5 forward edge types (+5 reverse -> 10 total)
# ------------------------------------------------------------------------------
FORWARD_EDGE_TYPES: List[str] = ["AST", "CFG", "CDG", "DDG", "CALL"]
EDGE_TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(FORWARD_EDGE_TYPES)}
NUM_FORWARD_EDGE_TYPES = len(FORWARD_EDGE_TYPES)  # 5
NUM_EDGE_TYPES = NUM_FORWARD_EDGE_TYPES * 2       # 10

# ------------------------------------------------------------------------------
# Security & syntax keyword sets (6 node-level flags)
# ------------------------------------------------------------------------------
DANGEROUS_FUNCS = {
    "strcpy", "strncpy", "strcat", "strncat", "sprintf", "vsprintf", "snprintf",
    "vsnprintf", "gets", "fgets", "scanf", "sscanf", "fscanf", "vscanf",
    "memcpy", "memmove", "memset", "memcmp", "bcopy", "bzero", "strtok",
    "system", "popen", "exec", "execl", "execlp", "execle", "execv", "execvp",
    "execve", "eval", "dlopen", "tmpnam", "mktemp", "realpath", "getwd",
    "printf", "fprintf", "vprintf", "vfprintf", "syslog", "copy_from_user",
    "copy_to_user", "strncpy_from_user", "get_user", "put_user", "strlcpy",
}

MEMORY_FUNCS = {
    "malloc", "calloc", "realloc", "free", "alloca", "new", "delete",
    "kmalloc", "kzalloc", "kcalloc", "krealloc", "kfree", "vmalloc", "vfree",
    "devm_kmalloc", "devm_kzalloc", "g_malloc", "g_malloc0", "g_realloc", "g_free",
    "av_malloc", "av_mallocz", "av_realloc", "av_free", "av_freep", "xmalloc", "zfree",
    "strdup", "strndup", "wcsdup", "mmap", "munmap", "kmem_cache_alloc", "kmem_cache_free",
}

ALLOC_FUNCS = {
    "malloc", "calloc", "realloc", "alloca", "new", "kmalloc", "kzalloc",
    "kcalloc", "krealloc", "vmalloc", "devm_kmalloc", "devm_kzalloc",
    "g_malloc", "g_malloc0", "g_realloc", "av_malloc", "av_mallocz", "av_realloc",
    "xmalloc", "strdup", "strndup", "wcsdup", "mmap", "kmem_cache_alloc",
}

FREE_FUNCS = {
    "free", "delete", "kfree", "vfree", "g_free", "av_free", "av_freep",
    "zfree", "munmap", "kmem_cache_free",
}

BOUNDS_TOKENS = {
    "sizeof", "null", "nullptr", "len", "length", "size", "count", "cnt",
    "limit", "max", "min", "bound", "bounds", "capacity", "cap", "nbytes",
    "offset", "idx", "index", "buflen", "bufsize", "assert", "BUG_ON", "WARN_ON",
}

CONTROL_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default",
    "goto", "break", "continue", "return", "try", "catch", "throw",
}

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_FMT_SPEC_RE = re.compile(r"%[-+0 #]*\d*(?:\.\d+)?[hlLqjzt]*[sSxXnpo]")
_CAST_RE = re.compile(r"\(\s*(?:unsigned|signed|const|volatile|struct|static)?\s*(?:int|char|short|long|size_t|ssize_t|uint\d+_t|int\d+_t|void)\s*\*?\s*\)")
_ASSIGN_IN_IF_RE = re.compile(r"\bif\s*\([^)]*[^=!<>]=[^=][^)]*\)")
_PTR_DEREF_RE = re.compile(r"->|\*[A-Za-z_(]|&[A-Za-z_]")
_ARRAY_IDX_RE = re.compile(r"\[[^\]]+\]")
_ARITH_OP_RE = re.compile(r"\+\+|--|<<|>>|\+=|-=|\*=|/=|%=|[+\-*/%]")
_CMP_OP_RE = re.compile(r"<=|>=|==|!=|<|>")

GRAPH_VEC_DIM = 32
CODE_VEC_DIM = 32
NUM_SEC_FLAGS = 6


def map_node_type_id(raw_type: str) -> int:
    t = (raw_type or "UNKNOWN").strip().upper()
    t = NODE_TYPE_ALIASES.get(t, t)
    return NODE_TYPE_TO_ID.get(t, NODE_TYPE_TO_ID["UNKNOWN"])


def map_edge_type_id(raw_type: str) -> int:
    t = (raw_type or "AST").strip().upper()
    if t in EDGE_TYPE_TO_ID:
        return EDGE_TYPE_TO_ID[t]
    if "DDG" in t or "REACHING_DEF" in t or "DATA" in t:
        return EDGE_TYPE_TO_ID["DDG"]
    if "CDG" in t or "CONTROL" in t:
        return EDGE_TYPE_TO_ID["CDG"]
    if "CFG" in t:
        return EDGE_TYPE_TO_ID["CFG"]
    if "CALL" in t or "ARG" in t or "REF" in t:
        return EDGE_TYPE_TO_ID["CALL"]
    return EDGE_TYPE_TO_ID["AST"]


def compute_node_security_flags(node: DotNode) -> List[float]:
    """Compute 6 binary security / syntax flags for a single CPG node."""
    code = node.code or ""
    name = node.name or ""
    ntype = (node.node_type or "").upper()
    combined = f"{name} {code}"
    idents = {tok.lower() for tok in _IDENT_RE.findall(combined)}

    f_dangerous = 1.0 if (
        any(tok in DANGEROUS_FUNCS for tok in idents)
        or (name.lower() in DANGEROUS_FUNCS)
        or bool(_FMT_SPEC_RE.search(code))
    ) else 0.0

    f_mem = 1.0 if (
        any(tok in MEMORY_FUNCS for tok in idents)
        or (name.lower() in MEMORY_FUNCS)
    ) else 0.0

    f_ptr_arr = 1.0 if (
        ntype == "FIELD_IDENTIFIER"
        or "->" in code
        or "[" in code
        or "]" in code
        or "<operator>.indirection" in name.lower()
        or "<operator>.indexaccess" in name.lower()
        or "<operator>.addressof" in name.lower()
        or "<operator>.fieldaccess" in name.lower()
        or bool(_PTR_DEREF_RE.search(code))
    ) else 0.0

    f_bounds = 1.0 if (
        any(tok in BOUNDS_TOKENS for tok in idents)
        or bool(_CMP_OP_RE.search(code))
        or "<operator>.equals" in name.lower()
        or "<operator>.notequals" in name.lower()
        or "<operator>.lessthan" in name.lower()
        or "<operator>.lessequalsthan" in name.lower()
        or "<operator>.greaterthan" in name.lower()
        or "<operator>.greaterequalsthan" in name.lower()
    ) else 0.0

    f_arith_cast = 1.0 if (
        bool(_CAST_RE.search(code))
        or "<operator>.cast" in name.lower()
        or "<operator>.addition" in name.lower()
        or "<operator>.subtraction" in name.lower()
        or "<operator>.multiplication" in name.lower()
        or "<operator>.division" in name.lower()
        or "<operator>.shiftleft" in name.lower()
        or "<operator>.shiftright" in name.lower()
        or bool(_ARITH_OP_RE.search(code))
    ) else 0.0

    f_ctrl = 1.0 if (
        ntype in ("CONTROL_STRUCTURE", "RETURN", "JUMP_TARGET")
        or any(tok in CONTROL_KEYWORDS for tok in idents)
    ) else 0.0

    return [f_dangerous, f_mem, f_ptr_arr, f_bounds, f_arith_cast, f_ctrl]


def _safe_float_vec(vals: List[float], expected_dim: int) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float32)
    if arr.shape[0] < expected_dim:
        arr = np.pad(arr, (0, expected_dim - arr.shape[0]))
    elif arr.shape[0] > expected_dim:
        arr = arr[:expected_dim]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Guarantee strictly non-zero vector (epsilon fallback only if literally all zero)
    if float(np.abs(arr).sum()) == 0.0:
        arr[0] = 1e-3
    return arr


def extract_graph_vec(
    graph: ParsedDotGraph,
    node_type_ids: List[int],
    node_flags: List[List[float]],
    forward_edge_types: List[int],
    code: str = "",
) -> np.ndarray:
    """Compute a 32-dim non-zero structural & security feature vector for a CPG."""
    n = max(len(node_type_ids), 1)
    e = len(forward_edge_types)
    has_nodes = len(node_type_ids) > 0

    # Degree stats on forward edges
    out_deg: Dict[str, int] = {}
    in_deg: Dict[str, int] = {}
    for edge in graph.edges:
        out_deg[edge.src] = out_deg.get(edge.src, 0) + 1
        in_deg[edge.dst] = in_deg.get(edge.dst, 0) + 1
    degs = [out_deg.get(nid, 0) + in_deg.get(nid, 0) for nid in graph.nodes.keys()]
    avg_deg = float(np.mean(degs)) if degs else 0.0
    max_deg = float(np.max(degs)) if degs else 0.0
    std_deg = float(np.std(degs)) if degs else 0.0
    density = float(e) / float(max(n * (n - 1), 1))

    # Edge type counts & ratios (5 types)
    e_counts = [0] * NUM_FORWARD_EDGE_TYPES
    for et in forward_edge_types:
        if 0 <= et < NUM_FORWARD_EDGE_TYPES:
            e_counts[et] += 1
    e_denom = max(e, 1)
    e_ratios = [c / e_denom for c in e_counts]

    # Node type ratios for key semantic node types (9 types)
    nt_counts = [0] * NUM_NODE_TYPES
    for nt in node_type_ids:
        if 0 <= nt < NUM_NODE_TYPES:
            nt_counts[nt] += 1

    # Aggregated security flag ratios (6 dims) + raw counts
    if node_flags:
        flags_arr = np.asarray(node_flags, dtype=np.float32)
        flag_means = flags_arr.mean(axis=0).tolist()
        flag_sums = flags_arr.sum(axis=0).tolist()
    else:
        flag_means = [0.0] * 6
        flag_sums = [0.0] * 6

    # Cyclomatic complexity proxy: CFG branches (decisions + 1)
    ctrl_count = nt_counts[NODE_TYPE_TO_ID["CONTROL_STRUCTURE"]]
    cfg_count = e_counts[EDGE_TYPE_TO_ID["CFG"]]
    ddg_count = e_counts[EDGE_TYPE_TO_ID["DDG"]]
    cdg_count = e_counts[EDGE_TYPE_TO_ID["CDG"]]
    cyclomatic = float(max(cfg_count - n + 2, ctrl_count + 1))

    # Unique code lines covered by nodes
    lines = {nd.line_number for nd in graph.nodes.values() if nd.line_number > 0}
    code_lines = max(len((code or "").splitlines()), len(lines), 1)
    unknown_ratio = nt_counts[NODE_TYPE_TO_ID["UNKNOWN"]] / n

    # Alloc/free balance from node text
    all_node_code = " ".join((nd.code or "") for nd in graph.nodes.values())
    node_idents = [tok.lower() for tok in _IDENT_RE.findall(all_node_code)]
    n_alloc = sum(1 for t in node_idents if t in ALLOC_FUNCS)
    n_free = sum(1 for t in node_idents if t in FREE_FUNCS)
    alloc_free_diff = math.tanh((n_alloc - n_free) / 3.0)

    vals: List[float] = [
        math.log1p(len(node_type_ids)) if has_nodes else 0.0,  # 0
        math.log1p(e),                                          # 1
        avg_deg,                                                # 2
        math.log1p(max_deg),                                    # 3
        std_deg,                                                # 4
        math.log1p(density * 100.0),                            # 5
        e_ratios[0],  # AST ratio                               # 6
        e_ratios[1],  # CFG ratio                               # 7
        e_ratios[2],  # CDG ratio                               # 8
        e_ratios[3],  # DDG ratio                               # 9
        e_ratios[4],  # CALL ratio                              # 10
        nt_counts[NODE_TYPE_TO_ID["CALL"]] / n,                 # 11
        nt_counts[NODE_TYPE_TO_ID["CONTROL_STRUCTURE"]] / n,    # 12
        nt_counts[NODE_TYPE_TO_ID["IDENTIFIER"]] / n,           # 13
        nt_counts[NODE_TYPE_TO_ID["LITERAL"]] / n,              # 14
        nt_counts[NODE_TYPE_TO_ID["LOCAL"]] / n,                # 15
        nt_counts[NODE_TYPE_TO_ID["RETURN"]] / n,               # 16
        nt_counts[NODE_TYPE_TO_ID["BLOCK"]] / n,                # 17
        nt_counts[NODE_TYPE_TO_ID["FIELD_IDENTIFIER"]] / n,     # 18
        unknown_ratio,                                          # 19
        flag_means[0],  # dangerous call node ratio             # 20
        flag_means[1],  # memory func node ratio                # 21
        flag_means[2],  # ptr/array node ratio                  # 22
        flag_means[3],  # bounds/null check node ratio          # 23
        flag_means[4],  # arith/cast node ratio                 # 24
        flag_means[5],  # control/jump node ratio               # 25
        math.log1p(flag_sums[0]),                               # 26
        math.log1p(cyclomatic),                                 # 27
        float(ddg_count) / float(max(ctrl_count, 1)),           # 28
        float(cdg_count) / float(max(n, 1)),                    # 29
        alloc_free_diff,                                        # 30
        math.log1p(code_lines),                                 # 31
    ]
    return _safe_float_vec(vals, GRAPH_VEC_DIM)


def extract_code_vec(code: str) -> np.ndarray:
    """Compute a 32-dim non-zero lexical & vulnerability-pattern vector from raw C/C++ code."""
    raw = code or ""
    clean = strip_comments(raw)
    lines = raw.splitlines() or [""]
    n_lines = max(len(lines), 1)
    n_chars = max(len(clean), 1)

    line_lens = [len(ln) for ln in lines]
    avg_line_len = float(np.mean(line_lens))
    max_line_len = float(np.max(line_lens))

    # Brace nesting depth
    depth = 0
    max_depth = 0
    for ch in clean:
        if ch == "{":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch == "}":
            depth = max(0, depth - 1)

    idents = _IDENT_RE.findall(clean)
    idents_lower = [t.lower() for t in idents]
    n_idents = max(len(idents_lower), 1)
    unique_ratio = len(set(idents_lower)) / n_idents

    calls = [c.lower() for c in _CALL_RE.findall(clean)]
    n_calls = len(calls)

    n_danger = sum(1 for c in calls if c in DANGEROUS_FUNCS)
    n_alloc = sum(1 for c in calls if c in ALLOC_FUNCS)
    n_free = sum(1 for c in calls if c in FREE_FUNCS)
    n_ptr_deref = len(_PTR_DEREF_RE.findall(clean))
    n_arr_idx = len(_ARRAY_IDX_RE.findall(clean))
    n_casts = len(_CAST_RE.findall(clean))
    n_fmt = len(_FMT_SPEC_RE.findall(clean))
    n_assign_if = len(_ASSIGN_IN_IF_RE.findall(clean))
    n_cmp = len(_CMP_OP_RE.findall(clean))

    n_if = sum(1 for t in idents_lower if t == "if")
    n_else = sum(1 for t in idents_lower if t == "else")
    n_loop = sum(1 for t in idents_lower if t in ("for", "while", "do"))
    n_switch = sum(1 for t in idents_lower if t in ("switch", "case"))
    n_goto = sum(1 for t in idents_lower if t == "goto")
    n_return = sum(1 for t in idents_lower if t == "return")
    n_sizeof = sum(1 for t in idents_lower if t == "sizeof")
    n_null = sum(1 for t in idents_lower if t in ("null", "nullptr"))
    n_ifdef = len(re.findall(r"^\s*#\s*(?:if|ifdef|ifndef|define)", raw, re.MULTILINE))
    n_comments = max(0, len(raw) - len(clean))
    n_strings = len(re.findall(r'"(?:\\.|[^"\\])*"', clean))
    n_semicolons = clean.count(";")

    vals: List[float] = [
        math.log1p(n_lines),                      # 0
        math.log1p(n_chars),                      # 1
        avg_line_len / 100.0,                     # 2
        math.log1p(max_line_len),                 # 3
        float(max_depth),                         # 4
        unique_ratio,                             # 5
        math.log1p(n_calls),                      # 6
        math.log1p(n_danger),                     # 7
        n_danger / max(n_calls, 1),               # 8
        math.log1p(n_alloc),                      # 9
        math.log1p(n_free),                       # 10
        math.tanh((n_alloc - n_free) / 3.0),      # 11
        math.log1p(n_ptr_deref),                  # 12
        n_ptr_deref / n_lines,                    # 13
        math.log1p(n_arr_idx),                    # 14
        n_arr_idx / n_lines,                      # 15
        math.log1p(n_casts),                      # 16
        math.log1p(n_fmt),                        # 17
        float(n_assign_if),                       # 18
        math.log1p(n_cmp),                        # 19
        math.log1p(n_if),                         # 20
        math.log1p(n_else),                       # 21
        math.log1p(n_loop),                       # 22
        math.log1p(n_switch),                     # 23
        math.log1p(n_goto),                       # 24
        math.log1p(n_return),                     # 25
        math.log1p(n_sizeof),                     # 26
        math.log1p(n_null),                       # 27
        math.log1p(n_ifdef),                      # 28
        n_comments / max(len(raw), 1),            # 29
        math.log1p(n_strings),                    # 30
        n_semicolons / n_lines,                   # 31
    ]
    return _safe_float_vec(vals, CODE_VEC_DIM)


class FeatureScaler:
    """Simple numpy z-score scaler fit STRICTLY on the train split."""

    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
        self.mean = mean
        self.std = std

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        X = np.asarray(X, dtype=np.float32)
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std < 1e-6, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None, "Scaler must be fit first"
        X = np.asarray(X, dtype=np.float32)
        out = (X - self.mean) / self.std
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)

    def to_dict(self) -> Dict[str, List[float]]:
        assert self.mean is not None and self.std is not None
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, List[float]]) -> "FeatureScaler":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )
