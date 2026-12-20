"""Local CPU/GPU Inference CLI & Python API (`VulnerabilityPredictor`).

Loads the trained checkpoint + `vocab.json` + `scalers.json` extracted from `colab_outputs.zip`.
- Uses Joern CPG pipeline automatically if `joern` + `c2cpg.sh`/`joern-parse` are installed locally.
- Otherwise falls back gracefully to a lightweight syntax-token graph (clearly flagged)
  so the local Streamlit demo runs on any CPU laptop without installing Joern.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch
from scipy import sparse

# Compatibility shim for PyTorch 2.16+ (removed torch.jit.script) with torch_geometric
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj, *args, **kwargs: obj

from src.dot_parser import parse_dot_file
from src.features import ALLOC_FUNCS, DANGEROUS_FUNCS, FREE_FUNCS, FeatureScaler
from src.graph_builder import build_fallback_syntax_graph, build_pyg_data
from src.models.graph_transformer import DualStreamGraphTransformer
from src.tokenizer import head_tail_hf_ids, load_vocab
from src.utils import load_json, normalize_whitespace_for_transformer, run_cmd_with_tree_kill


class VulnerabilityPredictor:
    def __init__(
        self,
        model_dir: str | Path = "colab_outputs/models",
        export_script: str | Path = "joern/export_cpg.sc",
        device: Optional[str] = None,
    ):
        self.model_dir = Path(model_dir)
        self.export_script = Path(export_script)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Load vocab, graph_config, scalers
        self.vocab = load_vocab(self.model_dir / "vocab.json")
        self.graph_config = load_json(self.model_dir / "graph_config.json")
        scalers_dict = load_json(self.model_dir / "scalers.json")
        self.g_scaler = FeatureScaler.from_dict(scalers_dict["graph_vec"])
        self.c_scaler = FeatureScaler.from_dict(scalers_dict["code_vec"])
        self.max_seq_len = int(self.graph_config["max_seq_len"])

        # Load Graph Transformer checkpoint
        ckpt_path = self.model_dir / "best_graph_transformer.pt"
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.gt_model = DualStreamGraphTransformer(**ckpt["model_kwargs"]).to(self.device)
        self.gt_model.load_state_dict(ckpt["model_state_dict"])
        self.gt_model.eval()

        # Optional ML baseline (gracefully skip if local scikit-learn version differs from Colab)
        self.ml_bundle = None
        ml_path = self.model_dir / "ml_baseline.joblib"
        if ml_path.exists():
            try:
                self.ml_bundle = joblib.load(ml_path)
            except Exception as e:
                print(
                    f"[WARN] Could not load ml_baseline.joblib ({type(e).__name__}: {e}). "
                    "Continuing with GraphTransformer + UniXcoder. "
                    "(Tip: install scikit-learn==1.6.1 to also load ML_LogReg & ML_HistGB.)"
                )

        # Optional Ensemble metadata
        self.ensemble_meta = None
        meta_path = self.model_dir / "ensemble_meta.json"
        if meta_path.exists():
            self.ensemble_meta = load_json(meta_path)
            self.threshold = float(self.ensemble_meta.get("optimal_threshold", 0.5))
        else:
            self.threshold = 0.5

        # Optional UniXcoder (only loaded if present & transformers installed)
        self.ux_model = None
        self.ux_tokenizer = None
        ux_dir = self.model_dir / "unixcoder_best"
        if ux_dir.exists():
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self.ux_tokenizer = AutoTokenizer.from_pretrained(ux_dir)
                self.ux_model = AutoModelForSequenceClassification.from_pretrained(ux_dir).to(self.device)
                self.ux_model.eval()
            except Exception as e:
                print(f"[WARN] Could not load optional UniXcoder from {ux_dir}: {e}")

        # Detect Joern availability
        self.joern_bin = shutil.which("joern")
        self.frontend_bin = shutil.which("c2cpg.sh") or shutil.which("joern-parse")
        self.joern_available = bool(self.joern_bin and self.frontend_bin and self.export_script.exists())

    def _build_graph_with_joern(self, code: str):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_dir = tmp_p / "src"
            dot_dir = tmp_p / "dots"
            src_dir.mkdir()
            dot_dir.mkdir()
            (src_dir / "input_func.c").write_text(code, encoding="utf-8")
            bin_file = tmp_p / "cpg.bin"

            if self.frontend_bin.endswith("c2cpg.sh"):
                cmd1 = [self.frontend_bin, str(src_dir), "-o", str(bin_file)]
            else:
                cmd1 = [self.frontend_bin, str(src_dir), "--output", str(bin_file), "--language", "c"]
            rc1, _, _, to1 = run_cmd_with_tree_kill(cmd1, timeout_sec=60)
            if to1 or rc1 != 0 or not bin_file.exists():
                return None

            run_df = len(code.encode("utf-8")) <= 20480
            cmd2 = [
                self.joern_bin,
                "--script", str(self.export_script.resolve()),
                "--param", f"cpgFile={bin_file.resolve()}",
                "--param", f"outDir={dot_dir.resolve()}",
                "--param", f"runDataflow={'true' if run_df else 'false'}",
            ]
            rc2, _, _, to2 = run_cmd_with_tree_kill(cmd2, timeout_sec=90)
            dot_file = dot_dir / "input_func.dot"
            if to2 or not dot_file.exists():
                return None

            parsed = parse_dot_file(dot_file)
            data, _ = build_pyg_data(
                parsed=parsed,
                code=code,
                vocab=self.vocab,
                label=0,
                func_id="input_func",
                max_seq_len=self.max_seq_len,
            )
            return data

    def _inspect_security_signals(self, code: str) -> Dict[str, Any]:
        calls = [c.lower() for c in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)]
        return {
            "dangerous_calls": sorted(set(c for c in calls if c in DANGEROUS_FUNCS)),
            "alloc_calls": sorted(set(c for c in calls if c in ALLOC_FUNCS)),
            "free_calls": sorted(set(c for c in calls if c in FREE_FUNCS)),
            "has_bounds_check": bool(re.search(r"\b(sizeof|NULL|nullptr|len|size|limit)\b", code)),
            "pointer_ops_count": len(re.findall(r"->|\*[A-Za-z_(]|\[", code)),
            "num_lines": len(code.splitlines()),
        }

    @staticmethod
    def _logit(p: float, eps: float = 1e-5) -> float:
        p = float(np.clip(p, eps, 1.0 - eps))
        return float(np.log(p / (1.0 - p)))

    def predict(self, code: str, use_joern: bool = True) -> Dict[str, Any]:
        mode = "fallback_syntax_graph"
        data = None
        if use_joern and self.joern_available:
            data = self._build_graph_with_joern(code)
            if data is not None:
                mode = "joern_cpg"

        if data is None:
            data = build_fallback_syntax_graph(
                code=code,
                vocab=self.vocab,
                func_id="input_func",
                max_seq_len=self.max_seq_len,
            )

        raw_gvec = data.graph_vec.numpy()
        raw_cvec = data.code_vec.numpy()
        scaled_g = self.g_scaler.transform(raw_gvec)
        scaled_c = self.c_scaler.transform(raw_cvec)

        data_scaled = data.clone()
        data_scaled.graph_vec = torch.from_numpy(scaled_g).float()
        data_scaled.code_vec = torch.from_numpy(scaled_c).float()
        data_scaled = data_scaled.to(self.device)

        with torch.no_grad():
            gt_logits = self.gt_model(data_scaled)
            gt_prob = float(torch.softmax(gt_logits, dim=-1)[0, 1].item())

        model_probs: Dict[str, float] = {"GraphTransformer": gt_prob}

        if self.ml_bundle is not None:
            struct = np.hstack([scaled_g, scaled_c])
            X_tfidf = self.ml_bundle["tfidf"].transform([code])
            X_lr = sparse.hstack([X_tfidf, sparse.csr_matrix(struct * 0.25)], format="csr")
            X_svd = self.ml_bundle["svd"].transform(X_tfidf)
            X_hgb = np.hstack([X_svd, struct])
            model_probs["ML_LogReg"] = float(self.ml_bundle["lr"].predict_proba(X_lr)[0, 1])
            model_probs["ML_HistGB"] = float(self.ml_bundle["hgb"].predict_proba(X_hgb)[0, 1])

        if self.ux_model is not None and self.ux_tokenizer is not None:
            norm_code = normalize_whitespace_for_transformer(code)
            raw_ids = self.ux_tokenizer(norm_code, add_special_tokens=False, truncation=False)["input_ids"]
            cls_id = self.ux_tokenizer.cls_token_id or self.ux_tokenizer.bos_token_id
            sep_id = self.ux_tokenizer.sep_token_id or self.ux_tokenizer.eos_token_id
            pad_id = self.ux_tokenizer.pad_token_id or 1
            ids, mask = head_tail_hf_ids(raw_ids, cls_id, sep_id, pad_id, max_length=512, head_tokens=255, tail_tokens=255)
            with torch.no_grad():
                out = self.ux_model(
                    input_ids=torch.tensor([ids], dtype=torch.long, device=self.device),
                    attention_mask=torch.tensor([mask], dtype=torch.long, device=self.device),
                )
                model_probs["UniXcoder"] = float(torch.softmax(out.logits, dim=-1)[0, 1].item())

        # Compute calibrated ensemble score if all stacking models are loaded;
        # otherwise use the learned positive stacking weights restricted to available models.
        if self.ensemble_meta and all(m in model_probs for m in self.ensemble_meta["model_names"]):
            z = self.ensemble_meta["intercept"]
            for m, w in self.ensemble_meta["stacking_weights"].items():
                z += w * self._logit(model_probs[m])
            final_prob = float(1.0 / (1.0 + np.exp(-z)))
            decision_source = "calibrated_ensemble"
        elif self.ensemble_meta:
            weights = {
                m: max(float(w), 0.0)
                for m, w in self.ensemble_meta["stacking_weights"].items()
                if m in model_probs and float(w) > 0
            }
            if weights:
                w_sum = sum(weights.values())
                z = sum((w / w_sum) * self._logit(model_probs[m]) for m, w in weights.items())
                final_prob = float(1.0 / (1.0 + np.exp(-z)))
                decision_source = "partial_calibrated_ensemble"
            else:
                final_prob = float(np.mean(list(model_probs.values())))
                decision_source = "available_models_mean"
        else:
            final_prob = float(np.mean(list(model_probs.values())))
            decision_source = "available_models_mean"

        verdict = "VULNERABLE" if final_prob >= self.threshold else "SAFE"
        return {
            "verdict": verdict,
            "probability": final_prob,
            "threshold": self.threshold,
            "decision_source": decision_source,
            "graph_mode": mode,
            "num_nodes": int(data.x.size(0)),
            "num_edges": int(data.edge_index.size(1)),
            "model_probs": model_probs,
            "security_signals": self._inspect_security_signals(code),
        }


def format_terminal_report(res: Dict[str, Any], source_label: str = "input") -> str:
    prob = float(res["probability"])
    verdict = res["verdict"]
    bar_len = 24
    filled = int(round(max(0.0, min(1.0, prob)) * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)

    lines = [
        "",
        "=" * 60,
        f"  C/C++ VULNERABILITY REPORT  ({source_label})",
        "=" * 60,
        f"  Verdict        : {verdict}",
        f"  Risk Score     : [{bar}] {prob:.2%}",
        f"  Threshold      : {res['threshold']:.3f} ({res['decision_source']})",
        f"  Graph Mode     : {res['graph_mode']} ({res['num_nodes']} nodes, {res['num_edges']} edges)",
        "-" * 60,
        "  Per-Model Probabilities:",
    ]
    for m_name, m_prob in res["model_probs"].items():
        lines.append(f"    - {m_name:<18s}: {m_prob:.4f}")

    sig = res["security_signals"]
    lines.extend([
        "-" * 60,
        "  Static Security Signals:",
        f"    - Dangerous APIs   : {', '.join(sig['dangerous_calls']) if sig['dangerous_calls'] else 'None'}",
        f"    - Alloc Calls      : {', '.join(sig['alloc_calls']) if sig['alloc_calls'] else 'None'}",
        f"    - Free Calls       : {', '.join(sig['free_calls']) if sig['free_calls'] else 'None'}",
        f"    - Bounds/NULL Check: {sig['has_bounds_check']}",
        f"    - Pointer/Array Ops: {sig['pointer_ops_count']}",
        f"    - Lines            : {sig['num_lines']}",
        "=" * 60,
        "",
    ])
    return "\n".join(lines)


def _read_interactive_code() -> str:
    print("Paste your C/C++ function below. Type END on a new line when done:")
    buf: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        buf.append(line)
    return "\n".join(buf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Terminal C/C++ vulnerability detector (no Streamlit needed).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str, help="Path to C/C++ source file.")
    group.add_argument("--code", type=str, help="Inline C/C++ function string.")
    group.add_argument("--interactive", action="store_true", help="Paste a C/C++ function interactively in the terminal.")
    parser.add_argument("--model_dir", type=str, default="colab_outputs/models")
    parser.add_argument("--no-joern", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of the formatted terminal report.")
    args = parser.parse_args()

    if args.file:
        code = Path(args.file).read_text(encoding="utf-8", errors="replace")
        source_label = args.file
    elif args.code:
        code = args.code
        source_label = "inline"
    else:
        code = _read_interactive_code()
        source_label = "interactive"

    predictor = VulnerabilityPredictor(model_dir=args.model_dir)
    res = predictor.predict(code, use_joern=not args.no_joern)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_terminal_report(res, source_label=source_label))


if __name__ == "__main__":
    main()
