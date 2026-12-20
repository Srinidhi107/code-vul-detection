"""Calibrated Stacking Ensemble + Final Single-Shot Test Evaluation + Plots + Zip Export.

CRITICAL LEAKAGE GUARDRAILS:
- All model predictions are aligned strictly by `function_id` (common intersection).
- Stacking LogisticRegression weights & probability calibration are fit STRICTLY on `val`.
- Decision threshold (F1-optimal) is selected STRICTLY on `val`.
- Final evaluation on `test` runs ONCE using the frozen `val`-fit meta-learner & threshold.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.utils import compute_binary_metrics, load_config, save_json


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _load_prob_df(path: Path, col_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["function_id"] = df["function_id"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df.rename(columns={"prob": col_name})
    return df[["function_id", "label", col_name]]


def _align_models(model_files: Dict[str, Path]) -> Tuple[List[str], np.ndarray, Dict[str, np.ndarray]]:
    merged: Optional[pd.DataFrame] = None
    for name, path in model_files.items():
        df_m = _load_prob_df(path, name)
        if merged is None:
            merged = df_m
        else:
            merged = merged.merge(df_m, on="function_id", how="inner", suffixes=("", f"_dup_{name}"))
            dup_col = f"label_dup_{name}"
            if dup_col in merged.columns:
                assert (merged["label"] == merged[dup_col]).all(), f"Label mismatch for model '{name}'!"
                merged = merged.drop(columns=[dup_col])

    assert merged is not None and len(merged) > 0, "No overlapping function_ids across models!"
    fids = merged["function_id"].tolist()
    y = merged["label"].to_numpy(dtype=int)
    probs = {name: merged[name].to_numpy(dtype=np.float64) for name in model_files.keys()}
    for name, arr in probs.items():
        assert not np.isnan(arr).any(), f"NaN probabilities detected in model '{name}'!"
    return fids, y, probs


def _find_best_threshold_on_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 0.95,
    t_step: float = 0.005,
) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.arange(t_min, t_max + 1e-9, t_step):
        m = compute_binary_metrics(y_val, p_val, threshold=float(t))
        # Prefer higher F1; tie-break closer to 0.5
        if m["f1"] > best_f1 + 1e-9 or (abs(m["f1"] - best_f1) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t


def _plot_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, out_path: Path) -> None:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Safe (0)", "Vulnerable (1)"])
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Final Calibrated Ensemble — Test Confusion Matrix\n(threshold={threshold:.3f}, N={len(y_true):,})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_roc_pr_curves(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5))
    for name, probs in test_probs.items():
        lw = 2.5 if "Ensemble" in name else 1.5
        RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=ax_roc, plot_chance_level=(name == list(test_probs.keys())[-1]), linewidth=lw)
        PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=ax_pr, linewidth=lw)

    ax_roc.set_title("Test ROC Curves")
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=8)

    ax_pr.set_title("Test Precision-Recall Curves")
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_ensemble_and_export(cfg: Dict, copy_to_drive: bool = True, include_unixcoder_in_zip: bool = False) -> Dict:
    ecfg = cfg["ensemble"]
    out_dir = Path(ecfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = Path(cfg["joern"]["graph_dir"])

    # Discover available model predictions
    candidates = [
        ("GraphTransformer", Path(cfg["graph_transformer"]["output_dir"])),
        ("UniXcoder", Path(cfg["code_transformer"]["output_dir"])),
        ("ML_LogReg", Path(cfg["ml_baseline"]["output_dir"]), "lr"),
        ("ML_HistGB", Path(cfg["ml_baseline"]["output_dir"]), "hgb"),
    ]
    opt_gcb_dir = Path("outputs/graphcodebert")
    if (opt_gcb_dir / "val_probs.csv").exists() and (opt_gcb_dir / "test_probs.csv").exists():
        candidates.insert(2, ("GraphCodeBERT", opt_gcb_dir))

    val_files: Dict[str, Path] = {}
    test_files: Dict[str, Path] = {}
    for entry in candidates:
        if len(entry) == 2:
            name, mdir = entry
            vp, tp = mdir / "val_probs.csv", mdir / "test_probs.csv"
        else:
            name, mdir, prefix = entry
            vp, tp = mdir / f"{prefix}_val_probs.csv", mdir / f"{prefix}_test_probs.csv"
        if vp.exists() and tp.exists():
            val_files[name] = vp
            test_files[name] = tp

    if len(val_files) < 2:
        raise RuntimeError(f"Need at least 2 trained models to build an ensemble. Found: {list(val_files.keys())}")

    model_names = list(val_files.keys())
    print(f"[Ensemble] Aligning models on common function_ids: {model_names}")

    val_ids, y_val, val_probs = _align_models(val_files)
    test_ids, y_test, test_probs = _align_models(test_files)
    print(f"[Ensemble] Aligned counts -> val={len(val_ids):,}, test={len(test_ids):,}")
    assert len(set(val_ids) & set(test_ids)) == 0, "LEAKAGE: val and test share function_ids!"

    # Build logit design matrix for calibrated stacking (fit STRICTLY on val)
    X_val_logits = np.column_stack([_logit(val_probs[m]) for m in model_names])
    X_test_logits = np.column_stack([_logit(test_probs[m]) for m in model_names])

    meta_lr = LogisticRegression(
        C=float(ecfg["calibration_c"]),
        solver="lbfgs",
        max_iter=1000,
    )
    meta_lr.fit(X_val_logits, y_val)

    ens_val_prob = meta_lr.predict_proba(X_val_logits)[:, 1]
    ens_test_prob = meta_lr.predict_proba(X_test_logits)[:, 1]

    # Select optimal decision threshold STRICTLY on val
    best_thresh = _find_best_threshold_on_val(
        y_val, ens_val_prob,
        t_min=float(ecfg["threshold_min"]),
        t_max=float(ecfg["threshold_max"]),
        t_step=float(ecfg["threshold_step"]),
    )

    # Also compute fair val-tuned thresholds for single models for reference? Keep single models at 0.50 AND ensemble at val-tuned.
    print("\n[Ensemble] Learned Stacking Weights (fit strictly on VAL):")
    weights_dict: Dict[str, float] = {}
    for m, w in zip(model_names, meta_lr.coef_[0]):
        weights_dict[m] = float(w)
        print(f"  - {m:18s}: {w:+.4f}")
    print(f"  - Intercept         : {float(meta_lr.intercept_[0]):+.4f}")
    print(f"  - Optimal Threshold : {best_thresh:.3f} (tuned strictly on VAL)")

    # Final single-shot evaluation on TEST
    rows: List[Dict] = []
    curve_probs: Dict[str, np.ndarray] = {}

    for m in model_names:
        m_test = compute_binary_metrics(y_test, test_probs[m], threshold=0.5)
        rows.append({"model": m, **m_test})
        curve_probs[m] = test_probs[m]

    # Also add combined ML average if both LR and HGB exist
    if "ML_LogReg" in test_probs and "ML_HistGB" in test_probs:
        ml_avg = 0.5 * (test_probs["ML_LogReg"] + test_probs["ML_HistGB"])
        rows.append({"model": "ML_Baseline_Avg", **compute_binary_metrics(y_test, ml_avg, threshold=0.5)})

    ens_test_m_05 = compute_binary_metrics(y_test, ens_test_prob, threshold=0.5)
    ens_test_m_opt = compute_binary_metrics(y_test, ens_test_prob, threshold=best_thresh)
    rows.append({"model": "Ensemble (t=0.500)", **ens_test_m_05})
    rows.append({"model": f"Final Ensemble (t={best_thresh:.3f})", **ens_test_m_opt})
    curve_probs["Final Calibrated Ensemble"] = ens_test_prob

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(out_dir / "metrics_comparison.csv", index=False)

    print("\n" + "=" * 96)
    print("FINAL TEST SET COMPARISON TABLE (Evaluated ONCE — Zero Test Tuning)")
    print("=" * 96)
    print(comp_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "threshold"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 96 + "\n")

    # Save ensemble metadata for local inference
    ensemble_meta = {
        "model_names": model_names,
        "stacking_weights": weights_dict,
        "intercept": float(meta_lr.intercept_[0]),
        "optimal_threshold": float(best_thresh),
        "val_count": int(len(val_ids)),
        "test_count": int(len(test_ids)),
        "test_metrics_final_ensemble": ens_test_m_opt,
    }
    save_json(ensemble_meta, out_dir / "ensemble_meta.json")
    save_json({"comparison": rows, "ensemble_meta": ensemble_meta}, out_dir / "metrics_comparison.json")

    pd.DataFrame({"function_id": val_ids, "label": y_val, "prob": ens_val_prob}).to_csv(
        out_dir / "ensemble_val_probs.csv", index=False
    )
    pd.DataFrame({"function_id": test_ids, "label": y_test, "prob": ens_test_prob}).to_csv(
        out_dir / "ensemble_test_probs.csv", index=False
    )

    # Generate diagnostic plots
    _plot_confusion_matrix(y_test, ens_test_prob, best_thresh, out_dir / "confusion_matrix.png")
    _plot_roc_pr_curves(y_test, curve_probs, out_dir / "roc_pr_curves.png")

    # Build colab_outputs.zip for easy download to local laptop
    zip_path = out_dir / ecfg["bundle_zip_name"]
    files_to_pack = [
        (Path(cfg["graph_transformer"]["output_dir"]) / "best_graph_transformer.pt", "models/best_graph_transformer.pt"),
        (graph_dir / "vocab.json", "models/vocab.json"),
        (graph_dir / "scalers.json", "models/scalers.json"),
        (graph_dir / "graph_config.json", "models/graph_config.json"),
        (graph_dir / "graph_manifest.csv", "metrics/graph_manifest.csv"),
        (Path(cfg["ml_baseline"]["output_dir"]) / "ml_baseline.joblib", "models/ml_baseline.joblib"),
        (out_dir / "ensemble_meta.json", "models/ensemble_meta.json"),
        (out_dir / "metrics_comparison.csv", "metrics/metrics_comparison.csv"),
        (out_dir / "metrics_comparison.json", "metrics/metrics_comparison.json"),
        (out_dir / "confusion_matrix.png", "plots/confusion_matrix.png"),
        (out_dir / "roc_pr_curves.png", "plots/roc_pr_curves.png"),
        (Path(cfg["dataset"]["data_dir"]) / "dataset_summary.json", "metrics/dataset_summary.json"),
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_p, arc_p in files_to_pack:
            if src_p.exists():
                zf.write(src_p, arcname=arc_p)
        if include_unixcoder_in_zip:
            ux_dir = Path(cfg["code_transformer"]["output_dir"]) / "best_model"
            if ux_dir.exists():
                for fp in ux_dir.rglob("*"):
                    if fp.is_file():
                        zf.write(fp, arcname=f"models/unixcoder_best/{fp.relative_to(ux_dir)}")

    print(f"[Export] Created {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")

    # Copy outputs & zip to Google Drive
    if copy_to_drive and Path("/content/drive/MyDrive").exists():
        drive_out = Path(cfg["drive"]["root_dir"]) / "outputs"
        drive_out.mkdir(parents=True, exist_ok=True)
        for fname in ["colab_outputs.zip", "metrics_comparison.csv", "metrics_comparison.json", "ensemble_meta.json", "confusion_matrix.png", "roc_pr_curves.png"]:
            src = out_dir / fname
            if src.exists():
                shutil.copy2(src, drive_out / fname)
        # Also save UniXcoder best checkpoint to Drive separately (large ~500 MB)
        ux_dir = Path(cfg["code_transformer"]["output_dir"]) / "best_model"
        if ux_dir.exists():
            drive_ux = drive_out / "unixcoder_best"
            if drive_ux.exists():
                shutil.rmtree(drive_ux, ignore_errors=True)
            shutil.copytree(ux_dir, drive_ux)
        print(f"[Drive] Saved final outputs + colab_outputs.zip + unixcoder_best -> {drive_out}")

    return ensemble_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit calibrated stacking ensemble on val and evaluate once on test.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--no-drive-copy", action="store_true")
    parser.add_argument("--include-unixcoder-in-zip", action="store_true")
    args = parser.parse_args()
    run_ensemble_and_export(
        load_config(args.config),
        copy_to_drive=not args.no_drive_copy,
        include_unixcoder_in_zip=args.include_unixcoder_in_zip,
    )


if __name__ == "__main__":
    main()
