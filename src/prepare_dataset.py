"""Download, verify schema, clean, deduplicate, balance (12k), and split Big-Vul.

Guarantees:
1. Checks available Big-Vul HuggingFace dataset IDs and prints exact schema.
2. Cleans & deduplicates (whitespace-normalized SHA-256 hash) BEFORE splitting.
3. Drops any conflicting-label duplicate (same code labeled both 0 and 1).
4. Samples exact balanced 12,000 functions (6,000 vulnerable + 6,000 safe).
5. Stratified split: train=9,000, val=1,500, test=1,500.
6. Asserts ZERO cross-split duplicates on both `code_hash` and `function_id`.
7. Consistent `function_id` (`func_000000` .. `func_011999`) saved across all CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import canonical_code_hash, load_config, save_json, set_seed


def _detect_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def probe_and_load_bigvul(candidates: List[str]) -> Tuple[str, Any]:
    """Try candidate Big-Vul HuggingFace dataset IDs and return the first that loads."""
    from datasets import load_dataset

    errors: List[str] = []
    for ds_id in candidates:
        print(f"[Dataset] Checking HuggingFace ID: {ds_id} ...")
        try:
            ds = load_dataset(ds_id)
            print(f"[Dataset] SUCCESS: Loaded '{ds_id}'")
            print(f"[Dataset] Splits: {list(ds.keys())}")
            for split_name, split_ds in ds.items():
                print(f"  - {split_name}: {len(split_ds):,} rows | columns: {split_ds.column_names}")
            return ds_id, ds
        except Exception as e:
            msg = f"{ds_id}: {type(e).__name__}: {e}"
            print(f"  [SKIP] {msg}")
            errors.append(msg)

    raise RuntimeError(
        "None of the Big-Vul HuggingFace dataset candidates could be loaded:\n"
        + "\n".join(errors)
    )


def prepare_bigvul_12k(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    set_seed(seed)

    dcfg = cfg["dataset"]
    out_dir = Path(dcfg["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    test_csv = out_dir / "test.csv"
    all_csv = out_dir / "all_12k.csv"
    summary_path = out_dir / "dataset_summary.json"

    if not force and all(p.exists() for p in (train_csv, val_csv, test_csv, summary_path)):
        print(f"[Dataset] Found existing clean splits in {out_dir}. Skipping download (use --force to rebuild).")
        import json
        return json.loads(summary_path.read_text(encoding="utf-8"))

    ds_id, ds = probe_and_load_bigvul(dcfg["hf_dataset_candidates"])

    # Combine all available upstream splits BEFORE deduplication so we eliminate
    # any pre-existing upstream train/val/test leakage!
    frames: List[pd.DataFrame] = []
    first_cols: Optional[List[str]] = None
    for split_name, split_ds in ds.items():
        if first_cols is None:
            first_cols = list(split_ds.column_names)
        df_s = split_ds.to_pandas()
        df_s["_orig_split"] = split_name
        frames.append(df_s)

    raw_df = pd.concat(frames, ignore_index=True)
    print(f"[Dataset] Combined raw rows across all upstream splits: {len(raw_df):,}")

    # Detect schema columns dynamically
    cols = list(raw_df.columns)
    code_col = _detect_column(cols, ["func_before", "func", "code", "function"])
    label_col = _detect_column(cols, ["vul", "target", "label", "is_vulnerable"])
    project_col = _detect_column(cols, ["project", "repo", "repository"])
    cwe_col = _detect_column(cols, ["CWE ID", "cwe_id", "CWE", "cwe"])
    lang_col = _detect_column(cols, ["lang", "language"])

    if code_col is None or label_col is None:
        raise ValueError(
            f"Could not detect code/label columns in {ds_id}. Found columns: {cols}"
        )
    print(
        f"[Dataset] Detected schema -> code='{code_col}', label='{label_col}', "
        f"project='{project_col}', cwe='{cwe_col}', lang='{lang_col}'"
    )

    # Filter to C/C++ if a language column exists and contains non-C/C++ entries
    if lang_col is not None:
        langs = raw_df[lang_col].astype(str).str.lower().str.strip()
        c_mask = langs.isin({"c", "cpp", "c++", "cc", "cxx", "h", "hpp", "nan", "none", ""})
        if c_mask.sum() > 0 and c_mask.sum() < len(raw_df):
            print(f"[Dataset] Filtering language to C/C++: {c_mask.sum():,} / {len(raw_df):,} rows kept")
            raw_df = raw_df.loc[c_mask].copy()

    # Standardize core columns
    work = pd.DataFrame({
        "code": raw_df[code_col].astype(str).str.replace("\r\n", "\n", regex=False).str.replace("\r", "\n", regex=False).str.strip(),
        "label": pd.to_numeric(raw_df[label_col], errors="coerce"),
        "project": raw_df[project_col].astype(str).fillna("unknown") if project_col else "unknown",
        "cwe_id": raw_df[cwe_col].astype(str).fillna("unknown") if cwe_col else "unknown",
    })

    # Clean invalid labels / nulls / tiny or gigantic code dumps
    before_clean = len(work)
    work = work.dropna(subset=["label"])
    work["label"] = work["label"].astype(int)
    work = work[work["label"].isin([0, 1])]
    work = work[~work["code"].isin(["", "nan", "None", "null"])]

    min_chars = int(dcfg["min_code_chars"])
    min_lines = int(dcfg["min_code_lines"])
    max_bytes = int(dcfg["max_code_bytes"])

    work["_n_chars"] = work["code"].str.len()
    work["_n_lines"] = work["code"].str.count("\n") + 1
    work["_n_bytes"] = work["code"].apply(lambda s: len(s.encode("utf-8", errors="ignore")))
    work = work[
        (work["_n_chars"] >= min_chars)
        & (work["_n_lines"] >= min_lines)
        & (work["_n_bytes"] <= max_bytes)
    ].copy()
    print(f"[Dataset] After cleaning (null/tiny/oversized): {len(work):,} / {before_clean:,} rows")

    # Deduplicate BEFORE splitting using canonical whitespace-insensitive hash
    print("[Dataset] Computing canonical SHA-256 hashes for deduplication...")
    work["code_hash"] = work["code"].apply(canonical_code_hash)

    # Drop ALL copies of any function that appears with conflicting labels (0 and 1)
    label_nunique = work.groupby("code_hash")["label"].nunique()
    conflicting_hashes = set(label_nunique[label_nunique > 1].index)
    if conflicting_hashes:
        before_conflict = len(work)
        work = work[~work["code_hash"].isin(conflicting_hashes)].copy()
        print(
            f"[Dataset] Dropped {len(conflicting_hashes):,} conflicting-label hashes "
            f"({before_conflict - len(work):,} rows removed)"
        )

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["code_hash"], keep="first").reset_index(drop=True)
    print(f"[Dataset] After deduplication: {len(work):,} unique functions (removed {before_dedup - len(work):,} dupes)")

    vuln_df = work[work["label"] == 1].copy()
    safe_df = work[work["label"] == 0].copy()
    print(f"[Dataset] Unique pool -> vulnerable={len(vuln_df):,}, safe={len(safe_df):,}")

    n_vuln = int(dcfg["num_vulnerable"])
    n_safe = int(dcfg["num_safe"])
    if len(vuln_df) < n_vuln or len(safe_df) < n_safe:
        raise ValueError(
            f"Insufficient unique functions for balanced {n_vuln}+{n_safe}: "
            f"got vuln={len(vuln_df)}, safe={len(safe_df)}"
        )

    vuln_sample = vuln_df.sample(n=n_vuln, random_state=seed)
    safe_sample = safe_df.sample(n=n_safe, random_state=seed)
    balanced = pd.concat([vuln_sample, safe_sample], ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Assign deterministic, consistent function_id across the entire project
    balanced["function_id"] = [f"func_{i:06d}" for i in range(len(balanced))]

    # Stratified split: train=9,000, val=1,500, test=1,500
    train_size = int(dcfg["train_size"])
    val_size = int(dcfg["val_size"])
    test_size = int(dcfg["test_size"])
    assert train_size + val_size + test_size == len(balanced), (
        f"Split sizes must sum to {len(balanced)}, got {train_size}+{val_size}+{test_size}"
    )

    train_df, temp_df = train_test_split(
        balanced,
        train_size=train_size,
        stratify=balanced["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_size,
        test_size=test_size,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.copy().reset_index(drop=True)
    val_df = val_df.copy().reset_index(drop=True)
    test_df = test_df.copy().reset_index(drop=True)
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Strict zero-leakage assertions across ALL splits
    h_tr, h_va, h_te = set(train_df["code_hash"]), set(val_df["code_hash"]), set(test_df["code_hash"])
    id_tr, id_va, id_te = set(train_df["function_id"]), set(val_df["function_id"]), set(test_df["function_id"])
    assert len(h_tr & h_va) == 0 and len(h_tr & h_te) == 0 and len(h_va & h_te) == 0, (
        "DATA LEAKAGE DETECTED: overlapping code_hash across splits!"
    )
    assert len(id_tr & id_va) == 0 and len(id_tr & id_te) == 0 and len(id_va & id_te) == 0, (
        "ID COLLISION DETECTED: overlapping function_id across splits!"
    )

    keep_cols = ["function_id", "split", "label", "code", "code_hash", "project", "cwe_id", "_n_bytes"]
    all_out = pd.concat([train_df, val_df, test_df], ignore_index=True)[keep_cols]
    all_out = all_out.rename(columns={"_n_bytes": "code_bytes"})

    train_out = train_df[keep_cols].rename(columns={"_n_bytes": "code_bytes"})
    val_out = val_df[keep_cols].rename(columns={"_n_bytes": "code_bytes"})
    test_out = test_df[keep_cols].rename(columns={"_n_bytes": "code_bytes"})

    train_out.to_csv(train_csv, index=False)
    val_out.to_csv(val_csv, index=False)
    test_out.to_csv(test_csv, index=False)
    all_out.to_csv(all_csv, index=False)

    summary = {
        "hf_dataset_id": ds_id,
        "upstream_columns": first_cols,
        "detected_columns": {
            "code": code_col,
            "label": label_col,
            "project": project_col,
            "cwe": cwe_col,
            "lang": lang_col,
        },
        "total_unique_pool": int(len(work)),
        "pool_vulnerable": int(len(vuln_df)),
        "pool_safe": int(len(safe_df)),
        "conflicting_hashes_dropped": int(len(conflicting_hashes)),
        "subset_total": int(len(all_out)),
        "splits": {
            "train": {
                "total": int(len(train_out)),
                "vul": int((train_out["label"] == 1).sum()),
                "safe": int((train_out["label"] == 0).sum()),
            },
            "val": {
                "total": int(len(val_out)),
                "vul": int((val_out["label"] == 1).sum()),
                "safe": int((val_out["label"] == 0).sum()),
            },
            "test": {
                "total": int(len(test_out)),
                "vul": int((test_out["label"] == 1).sum()),
                "safe": int((test_out["label"] == 0).sum()),
            },
        },
        "cross_split_hash_overlap": 0,
        "cross_split_id_overlap": 0,
        "oversize_gt_20kb_count": int((all_out["code_bytes"] > int(cfg["joern"]["oversize_skip_dataflow_bytes"])).sum()),
    }
    save_json(summary, summary_path)

    print("[Dataset] Saved clean balanced splits:")
    for s_name, stats in summary["splits"].items():
        print(f"  - {s_name:5s}: {stats['total']:,} rows (vul={stats['vul']:,}, safe={stats['safe']:,})")
    print(f"  - Cross-split hash overlaps: 0 (VERIFIED)")
    print(f"  - Functions >20 KB (will auto-skip ossdataflow): {summary['oversize_gt_20kb_count']:,}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare balanced 12k Big-Vul splits.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_bigvul_12k(load_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
