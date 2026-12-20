"""C/C++ Tokenizer, Train-Only Vocabulary Builder, and Head+Tail Truncation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
CLS_TOKEN = "<CLS>"
SEP_TOKEN = "<SEP>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, SEP_TOKEN]
PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3

# Preserves C/C++ identifiers, hex/dec numbers, strings, multi-char operators, punctuation
_C_TOKEN_RE = re.compile(
    r"""
    0[xX][0-9a-fA-F]+[uUlL]*           | # hex literal
    \d+\.\d+[fFlL]*                    | # float literal
    \d+[uUlL]*                         | # int literal
    "(?:\\.|[^"\\])*"                  | # string literal
    '(?:\\.|[^'\\])*'                  | # char literal
    [A-Za-z_][A-Za-z0-9_]*             | # identifier / keyword
    ->|<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|:: | # multi-char ops
    [^\s]                                # single punctuation/operator
    """,
    re.VERBOSE,
)

# Strip C/C++ comments before tokenizing code sequences
_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


def strip_comments(code: str) -> str:
    return _COMMENT_RE.sub(" ", code or "")


def _normalize_literal(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == '"' and tok[-1] == '"':
        # Keep format specifiers informative while preventing huge vocab blowup
        if "%" in tok:
            return "<FMT_STR>"
        return "<STR>"
    if len(tok) >= 2 and tok[0] == "'" and tok[-1] == "'":
        return "<CHAR>"
    if tok[0].isdigit():
        if tok in ("0", "1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "1024"):
            return tok
        if tok.startswith(("0x", "0X")):
            return "<HEX>"
        return "<NUM>"
    return tok


def tokenize_c_code(code: str, remove_comments: bool = True, normalize_literals: bool = True) -> List[str]:
    if not code:
        return []
    text = strip_comments(code) if remove_comments else code
    raw_tokens = _C_TOKEN_RE.findall(text)
    if normalize_literals:
        return [_normalize_literal(t) for t in raw_tokens]
    return raw_tokens


def build_vocab_from_train(
    train_codes: Iterable[str],
    max_vocab_size: int = 30000,
    min_freq: int = 2,
    node_codes: Optional[Iterable[str]] = None,
) -> Dict[str, int]:
    """Build token vocabulary STRICTLY from the train split only.

    Never pass validation or test code to this function.
    """
    counter: Counter[str] = Counter()
    for code in train_codes:
        counter.update(tokenize_c_code(code))
    if node_codes is not None:
        for nc in node_codes:
            if nc:
                counter.update(tokenize_c_code(nc, remove_comments=False))

    vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    remaining = max(0, max_vocab_size - len(SPECIAL_TOKENS))
    for tok, freq in counter.most_common():
        if freq < min_freq or len(vocab) >= len(SPECIAL_TOKENS) + remaining:
            break
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode_head_tail(
    code: str,
    vocab: Dict[str, int],
    max_seq_len: int = 512,
    add_special: bool = False,
) -> List[int]:
    """Encode C/C++ code with Head+Tail truncation (first half + last half).

    For max_seq_len=512 and add_special=False: first 256 + last 256 tokens.
    """
    toks = tokenize_c_code(code)
    unk = vocab.get(UNK_TOKEN, UNK_ID)
    pad = vocab.get(PAD_TOKEN, PAD_ID)
    ids = [vocab.get(t, unk) for t in toks]

    budget = max_seq_len - (2 if add_special else 0)
    if len(ids) > budget:
        head = budget // 2
        tail = budget - head
        ids = ids[:head] + ids[-tail:]

    if add_special:
        ids = [vocab.get(CLS_TOKEN, CLS_ID)] + ids + [vocab.get(SEP_TOKEN, SEP_ID)]

    if len(ids) < max_seq_len:
        ids.extend([pad] * (max_seq_len - len(ids)))
    return ids[:max_seq_len]


def encode_node_tokens(
    node_code: str,
    vocab: Dict[str, int],
    length: int = 10,
) -> List[int]:
    """Encode a single CPG node's CODE/NAME text into exactly `length` token IDs."""
    toks = tokenize_c_code(node_code or "", remove_comments=False)
    unk = vocab.get(UNK_TOKEN, UNK_ID)
    pad = vocab.get(PAD_TOKEN, PAD_ID)
    ids = [vocab.get(t, unk) for t in toks[:length]]
    if len(ids) < length:
        ids.extend([pad] * (length - len(ids)))
    return ids


def head_tail_hf_ids(
    input_ids: List[int],
    cls_id: int,
    sep_id: int,
    pad_id: int,
    max_length: int = 512,
    head_tokens: int = 255,
    tail_tokens: int = 255,
) -> Tuple[List[int], List[int]]:
    """Head+Tail truncation for HuggingFace Code Transformers (UniXcoder / GraphCodeBERT).

    Expects `input_ids` tokenized with `add_special_tokens=False`.
    Returns `(ids, attention_mask)` of exact length `max_length`.
    """
    budget = max_length - 2
    assert head_tokens + tail_tokens <= budget, "head_tokens + tail_tokens must be <= max_length - 2"
    if len(input_ids) > budget:
        kept = input_ids[:head_tokens] + input_ids[-tail_tokens:]
    else:
        kept = list(input_ids)

    ids = [cls_id] + kept + [sep_id]
    mask = [1] * len(ids)
    pad_len = max_length - len(ids)
    if pad_len > 0:
        ids.extend([pad_id] * pad_len)
        mask.extend([0] * pad_len)
    return ids[:max_length], mask[:max_length]


def save_vocab(vocab: Dict[str, int], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)


def load_vocab(path: str | Path) -> Dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
