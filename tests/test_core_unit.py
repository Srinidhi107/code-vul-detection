"""Lightweight CPU unit tests (no datasets, no Joern, no GPU, no PyTorch required)."""

from __future__ import annotations

import unittest

from src.dot_parser import parse_dot_text
from src.features import (
    CODE_VEC_DIM,
    GRAPH_VEC_DIM,
    compute_node_security_flags,
    extract_code_vec,
    extract_graph_vec,
    map_edge_type_id,
    map_node_type_id,
)
from src.tokenizer import (
    PAD_ID,
    UNK_ID,
    build_vocab_from_train,
    encode_head_tail,
    head_tail_hf_ids,
)
from src.utils import canonical_code_hash, normalize_whitespace_for_transformer


class TestDotParser(unittest.TestCase):
    def test_tricky_code_attrs_and_edges_not_misparsed(self):
        dot = r'''digraph "func_000001" {
  "100" [label="METHOD" NODE_TYPE="METHOD" CODE="void foo(struct S *p)" NAME="foo" LINE_NUMBER="1"];
  "101" [label="CALL" NODE_TYPE="CALL" CODE="strcpy(buf[i], p->name); /* \"102\" -> \"103\" [fake] */" NAME="strcpy" LINE_NUMBER="3"];
  "102" [label="LITERAL" NODE_TYPE="LITERAL" CODE="\"a]; b->c [x=1]\"" NAME="" LINE_NUMBER="4"];
  "103" [label="RETURN" NODE_TYPE="RETURN" CODE="return arr[0];" NAME="" LINE_NUMBER="5"];
  "100" -> "101" [label="AST" EDGE_TYPE="AST"];
  "101" -> "102" [label="CFG" EDGE_TYPE="CFG"];
  "101" -> "103" [label="DDG" EDGE_TYPE="DDG"];
  "100" -> "103" [label="CDG" EDGE_TYPE="CDG"];
}'''
        parsed = parse_dot_text(dot)
        self.assertEqual(len(parsed.nodes), 4)
        self.assertEqual(len(parsed.edges), 4)
        for nid, nd in parsed.nodes.items():
            self.assertNotEqual(nd.node_type, "UNKNOWN", f"Node {nid} misparsed as UNKNOWN!")
        self.assertEqual(parsed.nodes["101"].node_type, "CALL")
        self.assertIn("strcpy", parsed.nodes["101"].code)
        self.assertIn("p->name", parsed.nodes["101"].code)
        self.assertEqual({e.edge_type for e in parsed.edges}, {"AST", "CFG", "DDG", "CDG"})

    def test_legacy_joern_tuple_label(self):
        dot = '''digraph g {
  "1" [label="(CALL,memcpy(dst, src, n))"];
  "2" [label="(IDENTIFIER,dst)"];
  "1" -> "2" [label="AST: "];
}'''
        parsed = parse_dot_text(dot)
        self.assertEqual(len(parsed.nodes), 2)
        self.assertEqual(parsed.nodes["1"].node_type, "CALL")
        self.assertEqual(parsed.nodes["2"].node_type, "IDENTIFIER")
        self.assertEqual(len(parsed.edges), 1)
        self.assertEqual(parsed.edges[0].edge_type, "AST")


class TestTokenizer(unittest.TestCase):
    def test_head_tail_512(self):
        tokens = [f"tok_{i}" for i in range(800)]
        code = " ".join(tokens)
        vocab = build_vocab_from_train([code], max_vocab_size=2000, min_freq=1)
        ids = encode_head_tail(code, vocab, max_seq_len=512, add_special=False)
        self.assertEqual(len(ids), 512)
        self.assertEqual(ids[0], vocab["tok_0"])
        self.assertEqual(ids[255], vocab["tok_255"])
        self.assertEqual(ids[256], vocab["tok_544"])
        self.assertEqual(ids[-1], vocab["tok_799"])

    def test_train_only_vocab_excludes_val_token(self):
        vocab = build_vocab_from_train(["int a = 0; int a = 0;"], min_freq=2)
        self.assertIn("a", vocab)
        self.assertNotIn("secret_test_only_ident", vocab)
        ids = encode_head_tail("secret_test_only_ident", vocab, max_seq_len=8)
        self.assertEqual(ids[0], UNK_ID)
        self.assertEqual(ids[-1], PAD_ID)

    def test_hf_head_tail(self):
        raw = list(range(10, 1010))
        ids, mask = head_tail_hf_ids(raw, cls_id=0, sep_id=2, pad_id=1, max_length=512, head_tokens=255, tail_tokens=255)
        self.assertEqual(len(ids), 512)
        self.assertEqual(len(mask), 512)
        self.assertEqual(ids[0], 0)
        self.assertEqual(ids[-1], 2)
        self.assertEqual(ids[1], 10)
        self.assertEqual(ids[256], 1010 - 255)
        self.assertEqual(sum(mask), 512)


class TestFeaturesAndUtils(unittest.TestCase):
    def test_graph_and_code_vecs_nonzero_32d(self):
        code = """void f(char *s) {
    char buf[16];
    if (s == NULL) return;
    strcpy(buf, s);
}"""
        dot = '''digraph f {
  "1" [NODE_TYPE="METHOD" CODE="void f(char *s)" LINE_NUMBER="1"];
  "2" [NODE_TYPE="CALL" CODE="strcpy(buf, s)" NAME="strcpy" LINE_NUMBER="4"];
  "3" [NODE_TYPE="CONTROL_STRUCTURE" CODE="if (s == NULL)" LINE_NUMBER="3"];
  "1" -> "2" [EDGE_TYPE="AST"];
  "1" -> "3" [EDGE_TYPE="CFG"];
}'''
        parsed = parse_dot_text(dot)
        nt_ids = [map_node_type_id(n.node_type) for n in parsed.nodes.values()]
        flags = [compute_node_security_flags(n) for n in parsed.nodes.values()]
        e_ids = [map_edge_type_id(e.edge_type) for e in parsed.edges]

        # Node 2 is strcpy call -> dangerous flag == 1.0
        self.assertEqual(flags[1][0], 1.0)
        # Node 3 is if (s == NULL) -> bounds check & control flags == 1.0
        self.assertEqual(flags[2][3], 1.0)
        self.assertEqual(flags[2][5], 1.0)

        gv = extract_graph_vec(parsed, nt_ids, flags, e_ids, code=code)
        cv = extract_code_vec(code)
        self.assertEqual(gv.shape, (GRAPH_VEC_DIM,))
        self.assertEqual(cv.shape, (CODE_VEC_DIM,))
        self.assertGreater(abs(gv).sum(), 0.0)
        self.assertGreater(abs(cv).sum(), 0.0)

    def test_canonical_hash_dedup(self):
        c1 = "int foo(int x) {\n    return x + 1;\n}"
        c2 = "int   foo(int x) { return x + 1; }"
        self.assertEqual(canonical_code_hash(c1), canonical_code_hash(c2))
        norm = normalize_whitespace_for_transformer("a  \r\n\r\n\r\n\r\nb  ")
        self.assertEqual(norm, "a\n\nb")


if __name__ == "__main__":
    unittest.main()
