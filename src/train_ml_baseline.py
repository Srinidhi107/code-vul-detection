"""Train Tabular/TF-IDF ML Baselines: LogisticRegression + HistGradientBoosting.

Features (all fit strictly on `train`):
- TF-IDF (C/C++ aware token pattern, 1-2 ngrams)
- Standardized `code_vec` (32-dim) + `graph_vec` (32-dim)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.features import FeatureScaler, extract_code_vec
from src.utils import compute_binary_metrics, load_config, load_json, save_json, set_seed


def _align_split_features(
    df: pd.DataFrame,
    graphs: List,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Align CSV raw code with graph_vec & code_vec by `function_id`."""
    graph_map = {str(d.func_id): d for d in graphs}
    fids: List[str] = []
    codes: List[str] = []
    labels: List[int] = []
    g_vecs: List[np.ndarray] = []
    c_vecs: List[np.ndarray] = []

    for row in df.itertuples(index=False):
        fid = str(row.function_id)
        if fid not in graph_map:
            continue
        d = graph_map[fid]
        fids.append(fid)
        codes.append(str(row.code))
        labels.append(int(row.label))
        g_vecs.append(d.graph_vec.numpy().reshape(-1))
        c_vecs.append(d.code_vec.numpy().reshape(-1))

    return (
        fids,
        codes,
        np.asarray(labels, dtype=int),
        np.vstack(g_vecs).astype(np.float32),
        np.vstack(c_vecs).astype(np.float32),
    )


def train_ml_baselines(cfg: Dict) -> Dict:
    set_seed(int(cfg["seed"]))
    mcfg = cfg["ml_baseline"]
    dcfg = cfg["dataset"]
    jcfg = cfg["joern"]

    data_dir = Path(dcfg["data_dir"])
    graph_dir = Path(jcfg["graph_dir"])
    out_dir = Path(mcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    train_g = torch.load(graph_dir / "train_graphs.pt", weights_only=False)
    val_g = torch.load(graph_dir / "val_graphs.pt", weights_only=False)
    test_g = torch.load(graph_dir / "test_graphs.pt", weights_only=False)

    scalers = load_json(graph_dir / "scalers.json")
    g_scaler = FeatureScaler.from_dict(scalers["graph_vec"])
    c_scaler = FeatureScaler.from_dict(scalers["code_vec"])

    tr_ids, tr_codes, tr_y, tr_gv, tr_cv = _align_split_features(train_df, train_g)
    va_ids, va_codes, va_y, va_gv, va_cv = _align_split_features(val_df, val_g)
    te_ids, te_codes, te_y, te_gv, te_cv = _align_split_features(test_df, test_g)

    tr_struct = np.hstack([g_scaler.transform(tr_gv), c_scaler.transform(tr_cv)])
    va_struct = np.hstack([g_scaler.transform(va_gv), c_scaler.transform(va_cv)])
    te_struct = np.hstack([g_scaler.transform(te_gv), c_scaler.transform(te_cv)])

    print(f"[ML Baseline] Fitting TF-IDF strictly on train ({len(tr_codes):,} functions)...")
    tfidf = TfidfVectorizer(
        max_features=int(mcfg["tfidf_max_features"]),
        ngram_range=(int(mcfg["tfidf_ngram_min"]), int(mcfg["tfidf_ngram_max"])),
        sublinear_tf=True,
        token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|->|<<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^~<>=!;:,\[\]()]",
        min_df=2,
    )
    X_tr_tfidf = tfidf.fit_transform(tr_codes)
    X_va_tfidf = tfidf.transform(va_codes)
    X_te_tfidf = tfidf.transform(te_codes)

    # 1) LogisticRegression on sparse [TF-IDF, scaled graph_vec, scaled code_vec]
    X_tr_lr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(tr_struct * 0.25)], format="csr")
    X_va_lr = sparse.hstack([X_va_tfidf, sparse.csr_matrix(va_struct * 0.25)], format="csr")
    X_te_lr = sparse.hstack([X_te_tfidf, sparse.csr_matrix(te_struct * 0.25)], format="csr")

    print("[ML Baseline] Training LogisticRegression...")
    lr = LogisticRegression(
        C=float(mcfg["lr_c"]),
        max_iter=int(mcfg["lr_max_iter"]),
        random_state=int(cfg["seed"]),
        n_jobs=-1,
    )
    lr.fit(X_tr_lr, tr_y)
    lr_va_p = lr.predict_proba(X_va_lr)[:, 1]
    lr_te_p = lr.predict_proba(X_te_lr)[:, 1]
    lr_te_m = compute_binary_metrics(te_y, lr_te_p, threshold=0.5)
    print(f"  [LR]  TEST AUC={lr_te_m['roc_auc']:.4f}, F1={lr_te_m['f1']:.4f}, ACC={lr_te_m['accuracy']:.4f}")

    # 2) HistGradientBoosting on dense [SVD(TF-IDF), scaled graph_vec, scaled code_vec]
    n_svd = min(int(mcfg["svd_components"]), max(2, X_tr_tfidf.shape[1] - 1))
    print(f"[ML Baseline] Fitting TruncatedSVD({n_svd}) strictly on train...")
    svd = TruncatedSVD(n_components=n_svd, random_state=int(cfg["seed"]))
    X_tr_svd = svd.fit_transform(X_tr_tfidf)
    X_va_svd = svd.transform(X_va_tfidf)
    X_te_svd = svd.transform(X_te_tfidf)

    X_tr_hgb = np.hstack([X_tr_svd, tr_struct])
    X_va_hgb = np.hstack([X_va_svd, va_struct])
    X_te_hgb = np.hstack([X_te_svd, te_struct])

    print("[ML Baseline] Training HistGradientBoostingClassifier...")
    hgb = HistGradientBoostingClassifier(
        max_iter=int(mcfg["hgb_max_iter"]),
        learning_rate=float(mcfg["hgb_learning_rate"]),
        max_depth=int(mcfg["hgb_max_depth"]),
        early_stopping=True,
        random_state=int(cfg["seed"]),
    )
    hgb.fit(X_tr_hgb, tr_y)
    hgb_va_p = hgb.predict_proba(X_va_hgb)[:, 1]
    hgb_te_p = hgb.predict_proba(X_te_hgb)[:, 1]
    hgb_te_m = compute_binary_metrics(te_y, hgb_te_p, threshold=0.5)
    print(f"  [HGB] TEST AUC={hgb_te_m['roc_auc']:.4f}, F1={hgb_te_m['f1']:.4f}, ACC={hgb_te_m['accuracy']:.4f}")

    # Combined ML baseline average
    avg_va_p = 0.5 * (lr_va_p + hgb_va_p)
    avg_te_p = 0.5 * (lr_te_p + hgb_te_p)
    avg_te_m = compute_binary_metrics(te_y, avg_te_p, threshold=0.5)
    print(f"  [ML Avg] TEST AUC={avg_te_m['roc_auc']:.4f}, F1={avg_te_m['f1']:.4f}, ACC={avg_te_m['accuracy']:.4f}")

    # Save predictions
    pd.DataFrame({"function_id": va_ids, "label": va_y, "prob": lr_va_p}).to_csv(out_dir / "lr_val_probs.csv", index=False)
    pd.DataFrame({"function_id": te_ids, "label": te_y, "prob": lr_te_p}).to_csv(out_dir / "lr_test_probs.csv", index=False)
    pd.DataFrame({"function_id": va_ids, "label": va_y, "prob": hgb_va_p}).to_csv(out_dir / "hgb_val_probs.csv", index=False)
    pd.DataFrame({"function_id": te_ids, "label": te_y, "prob": hgb_te_p}).to_csv(out_dir / "hgb_test_probs.csv", index=False)
    pd.DataFrame({"function_id": va_ids, "label": va_y, "prob": avg_va_p}).to_csv(out_dir / "val_probs.csv", index=False)
    pd.DataFrame({"function_id": te_ids, "label": te_y, "prob": avg_te_p}).to_csv(out_dir / "test_probs.csv", index=False)

    joblib.dump({"tfidf": tfidf, "svd": svd, "lr": lr, "hgb": hgb}, out_dir / "ml_baseline.joblib")

    summary = {
        "lr_test_metrics": lr_te_m,
        "hgb_test_metrics": hgb_te_m,
        "ml_avg_test_metrics": avg_te_m,
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + code_vec + graph_vec ML baselines.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    train_ml_baselines(load_config(args.config))


if __name__ == "__main__":
    main()
