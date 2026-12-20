"""Batched Joern CPG Generation -> DOT Parsing -> Train-Only Vocab -> PyG `.pt` Graphs.

Key engineering guarantees:
1. Batches `.c` files through `c2cpg.sh` (or `joern-parse`) + `joern --script export_cpg.sc`.
2. Automatically routes functions >20 KB to `--no-dataflow` (skips `ossdataflow`).
3. Enforces subprocess tree-kill timeouts so Joern JVM/Scala never hangs.
4. If a normal batch times out with `ossdataflow`, automatically retries WITHOUT
   `ossdataflow` (and per-file bisect if needed) so good functions aren't wasted.
5. Builds `vocab.json` STRICTLY from the `train` split only (zero val/test leakage).
6. Fits `graph_vec` and `code_vec` z-score scalers STRICTLY on `train` only.
7. Deletes intermediate `.c`, `.bin`, `.dot` files immediately after each batch.
8. Caches consolidated `.pt` shards (`train_graphs.pt`, `val_graphs.pt`, `test_graphs.pt`)
   and per-batch DOT archives to Google Drive for fast, resumable Colab execution.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.dot_parser import parse_dot_file
from src.features import CODE_VEC_DIM, GRAPH_VEC_DIM, FeatureScaler, NUM_EDGE_TYPES, NUM_NODE_TYPES
from src.graph_builder import NODE_FEAT_DIM, NODE_TOK_LEN, build_pyg_data
from src.tokenizer import build_vocab_from_train, save_vocab
from src.utils import load_config, run_cmd_with_tree_kill, save_json, set_seed


def _find_joern_binaries() -> Tuple[str, str]:
    c2cpg = shutil.which("c2cpg.sh") or "/opt/joern/joern-cli/c2cpg.sh"
    joern_parse = shutil.which("joern-parse") or "/opt/joern/joern-cli/joern-parse"
    joern = shutil.which("joern") or "/opt/joern/joern-cli/joern"

    if Path(c2cpg).exists():
        frontend = c2cpg
    elif Path(joern_parse).exists():
        frontend = joern_parse
    else:
        raise FileNotFoundError("Neither c2cpg.sh nor joern-parse found. Run scripts/install_joern_colab.sh first.")

    if not Path(joern).exists():
        raise FileNotFoundError("joern binary not found. Run scripts/install_joern_colab.sh first.")
    return frontend, joern


def _run_joern_batch(
    rows: List[Dict],
    batch_id: str,
    run_dataflow: bool,
    frontend_bin: str,
    joern_bin: str,
    export_script: str,
    work_dir: Path,
    out_dot_dir: Path,
    c2cpg_timeout: int,
    joern_timeout: int,
    max_nodes: int,
) -> Tuple[List[str], bool]:
    """Run c2cpg + export_cpg.sc on a batch of rows. Returns (exported_func_ids, succeeded)."""
    src_dir = work_dir / f"{batch_id}_src"
    bin_file = work_dir / f"{batch_id}.bin"
    batch_dot_dir = work_dir / f"{batch_id}_dots"

    for p in (src_dir, batch_dot_dir):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True, exist_ok=True)
    if bin_file.exists():
        bin_file.unlink()

    env = os.environ.copy()
    env.setdefault("_JAVA_OPTIONS", "-Xmx6g")

    try:
        # Write <function_id>.c files
        for r in rows:
            (src_dir / f"{r['function_id']}.c").write_text(str(r["code"]), encoding="utf-8", errors="replace")

        # Step 1: CPG generation via c2cpg.sh (preferred) or joern-parse
        if frontend_bin.endswith("c2cpg.sh"):
            c2cpg_cmd = [frontend_bin, str(src_dir), "-o", str(bin_file)]
        else:
            c2cpg_cmd = [frontend_bin, str(src_dir), "--output", str(bin_file), "--language", "c"]

        rc, out, err, timed_out = run_cmd_with_tree_kill(c2cpg_cmd, timeout_sec=c2cpg_timeout, env=env)
        if timed_out or rc != 0 or not bin_file.exists():
            tail = (err or out or "")[-800:].strip()
            print(f"  [WARN] {batch_id} c2cpg failed (rc={rc}, timeout={timed_out})")
            if tail:
                print(f"    [c2cpg tail] {tail}")
            return [], False

        # Step 2: Export DOT files via Joern Scala script (with or without ossdataflow)
        joern_cmd = [
            joern_bin,
            "--script", str(Path(export_script).resolve()),
            "--param", f"cpgFile={bin_file.resolve()}",
            "--param", f"outDir={batch_dot_dir.resolve()}",
            "--param", f"runDataflow={'true' if run_dataflow else 'false'}",
            "--param", f"maxNodes={max_nodes}",
        ]
        rc, out, err, timed_out = run_cmd_with_tree_kill(joern_cmd, timeout_sec=joern_timeout, env=env)
        if timed_out or rc != 0:
            tail = (err or out or "")[-1200:].strip()
            print(f"  [WARN] {batch_id} joern export failed (rc={rc}, timeout={timed_out}, dataflow={run_dataflow})")
            if tail:
                print(f"    [joern tail] {tail}")
            if timed_out:
                return [], False

        exported_ids: List[str] = []
        for dot_path in batch_dot_dir.glob("*.dot"):
            if dot_path.stat().st_size > 20:
                target = out_dot_dir / dot_path.name
                shutil.move(str(dot_path), str(target))
                exported_ids.append(dot_path.stem)

        if not exported_ids and rc != 0:
            return [], False
        return exported_ids, True
    finally:
        # Clean up intermediate .c and .bin files immediately
        shutil.rmtree(src_dir, ignore_errors=True)
        shutil.rmtree(batch_dot_dir, ignore_errors=True)
        if bin_file.exists():
            try:
                bin_file.unlink()
            except OSError:
                pass


def _process_split_dots(
    df_split: pd.DataFrame,
    split_name: str,
    dot_dir: Path,
    frontend_bin: str,
    joern_bin: str,
    cfg: Dict,
    drive_dot_cache_dir: Optional[Path],
) -> Dict[str, bool]:
    """Generate DOT files for a split in resumable batches. Returns {func_id: dataflow_used}."""
    jcfg = cfg["joern"]
    batch_size = int(jcfg["batch_size"])
    oversize_bytes = int(jcfg["oversize_skip_dataflow_bytes"])
    c2cpg_timeout = int(jcfg["c2cpg_timeout_sec"])
    joern_timeout = int(jcfg["joern_script_timeout_sec"])
    no_df_timeout = int(jcfg["no_dataflow_timeout_sec"])
    max_nodes = int(jcfg["max_nodes_per_graph"])
    export_script = jcfg["export_script"]
    work_dir = Path(jcfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    split_dot_dir = dot_dir / split_name
    split_dot_dir.mkdir(parents=True, exist_ok=True)

    # Restore cached DOT tarball from Google Drive ONLY if non-empty (>1 KB)
    cache_tar = drive_dot_cache_dir / f"{split_name}_dots.tar.gz" if drive_dot_cache_dir else None
    if cache_tar and cache_tar.exists() and cache_tar.stat().st_size > 1024 and len(list(split_dot_dir.glob("*.dot"))) == 0:
        print(f"[Joern] Restoring cached DOT archive from Drive: {cache_tar} ({cache_tar.stat().st_size / 1e6:.2f} MB)")
        with tarfile.open(cache_tar, "r:gz") as tf:
            tf.extractall(path=split_dot_dir)
    elif cache_tar and cache_tar.exists() and cache_tar.stat().st_size <= 1024:
        print(f"[Joern] Removing empty/corrupt cache tarball: {cache_tar} ({cache_tar.stat().st_size} bytes)")
        cache_tar.unlink(missing_ok=True)

    existing_dots = {p.stem for p in split_dot_dir.glob("*.dot") if p.stat().st_size > 20}
    pending_df = df_split[~df_split["function_id"].isin(existing_dots)].copy()

    print(
        f"[Joern] Split '{split_name}': total={len(df_split):,}, "
        f"already_cached={len(existing_dots):,}, pending={len(pending_df):,}"
    )

    df_used: Dict[str, bool] = {fid: True for fid in existing_dots}

    if len(pending_df) > 0:
        # Separate normal (<=20KB) and oversized (>20KB -> skip ossdataflow)
        normal_rows = pending_df[pending_df["code_bytes"] <= oversize_bytes].to_dict("records")
        oversize_rows = pending_df[pending_df["code_bytes"] > oversize_bytes].to_dict("records")

        print(f"  Normal (<=20 KB, ossdataflow=ON): {len(normal_rows):,} | Oversized (>20 KB, ossdataflow=OFF): {len(oversize_rows):,}")

        # Process normal batches
        batches = [normal_rows[i : i + batch_size] for i in range(0, len(normal_rows), batch_size)]
        for b_idx, batch in enumerate(tqdm(batches, desc=f"Joern {split_name} (dataflow)")):
            b_id = f"{split_name}_df_{b_idx:04d}"
            ids, ok = _run_joern_batch(
                batch, b_id, True, frontend_bin, joern_bin, export_script,
                work_dir, split_dot_dir, c2cpg_timeout, joern_timeout, max_nodes,
            )
            if ok:
                for fid in ids:
                    df_used[fid] = True
                print(f"  [OK] {b_id}: +{len(ids)}/{len(batch)} DOTs (split_total={len(df_used):,})")
            else:
                # Fallback: retry failed batch WITHOUT ossdataflow so functions aren't lost
                print(f"  [RETRY] {b_id} retrying without ossdataflow...")
                ids2, ok2 = _run_joern_batch(
                    batch, f"{b_id}_nodf", False, frontend_bin, joern_bin, export_script,
                    work_dir, split_dot_dir, c2cpg_timeout, no_df_timeout, max_nodes,
                )
                if ok2:
                    for fid in ids2:
                        df_used[fid] = False
                    print(f"  [OK-noDF] {b_id}: +{len(ids2)}/{len(batch)} DOTs (split_total={len(df_used):,})")
                else:
                    # Bisect into smaller chunks of 50 without dataflow (fast, avoids 10-file storm)
                    for s_i in range(0, len(batch), 50):
                        sub = batch[s_i : s_i + 50]
                        ids3, _ = _run_joern_batch(
                            sub, f"{b_id}_sub_{s_i}", False, frontend_bin, joern_bin, export_script,
                            work_dir, split_dot_dir, c2cpg_timeout, no_df_timeout, max_nodes,
                        )
                        for fid in ids3:
                            df_used[fid] = False

        # Process oversized functions automatically WITHOUT ossdataflow
        ov_batch_size = max(10, batch_size // 4)
        ov_batches = [oversize_rows[i : i + ov_batch_size] for i in range(0, len(oversize_rows), ov_batch_size)]
        for b_idx, batch in enumerate(tqdm(ov_batches, desc=f"Joern {split_name} (>20KB no-df)")):
            b_id = f"{split_name}_ov_{b_idx:04d}"
            ids, ok = _run_joern_batch(
                batch, b_id, False, frontend_bin, joern_bin, export_script,
                work_dir, split_dot_dir, c2cpg_timeout, no_df_timeout, max_nodes,
            )
            if ok:
                for fid in ids:
                    df_used[fid] = False
            else:
                # Per-file fallback for truly problematic oversized functions
                for single in batch:
                    ids_s, _ = _run_joern_batch(
                        [single], f"{b_id}_{single['function_id']}", False,
                        frontend_bin, joern_bin, export_script,
                        work_dir, split_dot_dir, 60, 60, max_nodes,
                    )
                    for fid in ids_s:
                        df_used[fid] = False

        # Save compressed DOT backup to Drive ONLY if non-empty
        dot_count = sum(1 for _ in split_dot_dir.glob("*.dot"))
        if drive_dot_cache_dir is not None and dot_count > 0:
            drive_dot_cache_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Joern] Archiving {dot_count:,} {split_name} DOTs to Drive cache...")
            with tarfile.open(cache_tar, "w:gz") as tf:
                tf.add(split_dot_dir, arcname=".")
        elif dot_count == 0:
            print(f"  [ERROR] Split '{split_name}' produced 0 DOT files!")

    return df_used


def run_joern_to_pyg(cfg: Dict, use_drive_cache: bool = True, cleanup_dots: bool = True) -> None:
    set_seed(int(cfg["seed"]))
    dcfg = cfg["dataset"]
    jcfg = cfg["joern"]
    fcfg = cfg["features"]

    data_dir = Path(dcfg["data_dir"])
    dot_dir = Path(jcfg["dot_dir"])
    graph_dir = Path(jcfg["graph_dir"])
    graph_dir.mkdir(parents=True, exist_ok=True)

    drive_cache_dir = Path(jcfg["drive_cache_dir"]) if use_drive_cache and Path("/content/drive/MyDrive").exists() else None

    # Fast-path: if consolidated .pt graph archives already exist in Drive cache, restore and finish!
    if drive_cache_dir is not None:
        needed = ["train_graphs.pt", "val_graphs.pt", "test_graphs.pt", "vocab.json", "scalers.json", "graph_config.json", "graph_manifest.csv"]
        if all((drive_cache_dir / f).exists() for f in needed):
            print(f"[Joern] Restoring complete PyG graph cache from Google Drive: {drive_cache_dir}")
            for f in needed:
                shutil.copy2(drive_cache_dir / f, graph_dir / f)
            print("[Joern] Cache restored! Skipping Joern extraction.")
            return

    frontend_bin, joern_bin = _find_joern_binaries()
    print(f"[Joern] Using frontend={frontend_bin}, joern={joern_bin}")

    # Fast 1-function smoke test so any Joern/Scala error fails immediately with full logs
    smoke_work_dir = Path(jcfg["work_dir"])
    smoke_work_dir.mkdir(parents=True, exist_ok=True)
    smoke_ids, smoke_ok = _run_joern_batch(
        rows=[{"function_id": "smoke_test", "code": "int smoke_test(int x) { if (x > 0) return x + 1; return 0; }"}],
        batch_id="smoke",
        run_dataflow=False,
        frontend_bin=frontend_bin,
        joern_bin=joern_bin,
        export_script=jcfg["export_script"],
        work_dir=smoke_work_dir,
        out_dot_dir=smoke_work_dir,
        c2cpg_timeout=90,
        joern_timeout=90,
        max_nodes=100,
    )
    smoke_dot = smoke_work_dir / "smoke_test.dot"
    if smoke_dot.exists():
        smoke_dot.unlink()
    if not smoke_ok or not smoke_ids:
        raise RuntimeError(
            "Joern smoke test failed (could not export 1-line test function). "
            "Check the [c2cpg tail] / [joern tail] output printed above."
        )
    print("[Joern] Smoke test PASSED (export_cpg.sc works with this Joern version)!")

    splits = {
        "train": pd.read_csv(data_dir / "train.csv"),
        "val": pd.read_csv(data_dir / "val.csv"),
        "test": pd.read_csv(data_dir / "test.csv"),
    }

    # Step 1: Generate DOT files for all splits
    df_used_all: Dict[str, bool] = {}
    for s_name, df_s in splits.items():
        used = _process_split_dots(df_s, s_name, dot_dir, frontend_bin, joern_bin, cfg, drive_cache_dir)
        df_used_all.update(used)

    # Step 2: Build token vocabulary STRICTLY from `train` split only!
    print("[Vocab] Building token vocabulary STRICTLY from TRAIN split only...")
    train_df = splits["train"]
    train_node_codes: List[str] = []
    train_dot_dir = dot_dir / "train"
    for fid in train_df["function_id"]:
        p = train_dot_dir / f"{fid}.dot"
        if p.exists():
            parsed = parse_dot_file(p)
            for nd in parsed.nodes.values():
                if nd.code:
                    train_node_codes.append(nd.code)
                if nd.name:
                    train_node_codes.append(nd.name)

    vocab = build_vocab_from_train(
        train_codes=train_df["code"].astype(str).tolist(),
        max_vocab_size=int(fcfg["max_vocab_size"]),
        min_freq=int(fcfg["min_token_freq"]),
        node_codes=train_node_codes,
    )
    vocab_path = graph_dir / "vocab.json"
    save_vocab(vocab, vocab_path)
    print(f"[Vocab] Saved train-only vocab with {len(vocab):,} tokens -> {vocab_path}")

    # Step 3: Build PyG Data objects for train, val, test
    max_seq_len = int(fcfg["max_seq_len"])
    max_nodes = int(jcfg["max_nodes_per_graph"])
    manifest_rows: List[Dict] = []
    graphs_by_split: Dict[str, List] = {}

    for s_name, df_s in splits.items():
        split_dot_dir = dot_dir / s_name
        data_list = []
        unknown_ratios: List[float] = []
        node_counts: List[int] = []
        edge_counts: List[int] = []

        for row in tqdm(df_s.itertuples(index=False), total=len(df_s), desc=f"Building PyG {s_name}"):
            fid = str(row.function_id)
            label = int(row.label)
            code = str(row.code)
            dot_path = split_dot_dir / f"{fid}.dot"

            if not dot_path.exists():
                manifest_rows.append({
                    "function_id": fid, "split": s_name, "label": label,
                    "has_graph": False, "num_nodes": 0, "num_edges": 0,
                    "unknown_ratio": 1.0, "dataflow_enabled": False,
                })
                continue

            parsed = parse_dot_file(dot_path)
            data, stats = build_pyg_data(
                parsed=parsed,
                code=code,
                vocab=vocab,
                label=label,
                func_id=fid,
                max_seq_len=max_seq_len,
                max_nodes=max_nodes,
            )
            if data is None:
                manifest_rows.append({
                    "function_id": fid, "split": s_name, "label": label,
                    "has_graph": False, "num_nodes": 0, "num_edges": 0,
                    "unknown_ratio": 1.0, "dataflow_enabled": df_used_all.get(fid, False),
                })
                continue

            data_list.append(data)
            unknown_ratios.append(stats["unknown_ratio"])
            node_counts.append(stats["num_nodes"])
            edge_counts.append(stats["num_edges"])
            manifest_rows.append({
                "function_id": fid, "split": s_name, "label": label,
                "has_graph": True, "num_nodes": stats["num_nodes"],
                "num_edges": stats["num_edges"],
                "unknown_ratio": round(stats["unknown_ratio"], 5),
                "dataflow_enabled": bool(df_used_all.get(fid, False)),
            })

        graphs_by_split[s_name] = data_list
        mean_unk = float(np.mean(unknown_ratios)) if unknown_ratios else 1.0
        mean_n = float(np.mean(node_counts)) if node_counts else 0.0
        mean_e = float(np.mean(edge_counts)) if edge_counts else 0.0
        n_vul = sum(int(d.y.item()) == 1 for d in data_list)
        n_safe = sum(int(d.y.item()) == 0 for d in data_list)
        print(
            f"[PyG] {s_name:5s}: {len(data_list):,}/{len(df_s):,} graphs built "
            f"(vul={n_vul:,}, safe={n_safe:,}) | avg_nodes={mean_n:.1f}, avg_edges={mean_e:.1f}, "
            f"avg_UNKNOWN_ratio={mean_unk:.4%}"
        )

    # Step 4: Fit graph_vec & code_vec scalers STRICTLY on `train` only
    if len(graphs_by_split.get("train", [])) == 0:
        raise RuntimeError(
            "0 training graphs were generated by Joern! Check the [c2cpg tail] / [joern tail] logs above "
            "to inspect why Joern failed before continuing."
        )
    train_gvecs = np.vstack([d.graph_vec.numpy() for d in graphs_by_split["train"]])
    train_cvecs = np.vstack([d.code_vec.numpy() for d in graphs_by_split["train"]])
    g_scaler = FeatureScaler().fit(train_gvecs)
    c_scaler = FeatureScaler().fit(train_cvecs)

    scalers = {
        "graph_vec": g_scaler.to_dict(),
        "code_vec": c_scaler.to_dict(),
    }
    save_json(scalers, graph_dir / "scalers.json")

    # Apply scaling inside each split's Data objects? Keep RAW vectors inside .pt and scale
    # cleanly via `scalers.json` inside model training/inference so ML baseline and GT share exact values!
    for s_name, d_list in graphs_by_split.items():
        out_pt = graph_dir / f"{s_name}_graphs.pt"
        torch.save(d_list, out_pt)
        print(f"[PyG] Saved {out_pt} ({len(d_list):,} graphs, {out_pt.stat().st_size / 1e6:.1f} MB)")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(graph_dir / "graph_manifest.csv", index=False)

    graph_config = {
        "vocab_size": len(vocab),
        "max_seq_len": max_seq_len,
        "node_feat_dim": NODE_FEAT_DIM,
        "num_node_types": NUM_NODE_TYPES,
        "node_tok_len": NODE_TOK_LEN,
        "num_security_flags": 6,
        "num_edge_types": NUM_EDGE_TYPES,
        "graph_vec_dim": GRAPH_VEC_DIM,
        "code_vec_dim": CODE_VEC_DIM,
    }
    save_json(graph_config, graph_dir / "graph_config.json")

    # Step 5: Cache final consolidated .pt graphs & metadata to Google Drive
    if drive_cache_dir is not None:
        drive_cache_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["train_graphs.pt", "val_graphs.pt", "test_graphs.pt", "vocab.json", "scalers.json", "graph_config.json", "graph_manifest.csv"]:
            shutil.copy2(graph_dir / fname, drive_cache_dir / fname)
        print(f"[Drive] Cached PyG graphs + vocab + scalers -> {drive_cache_dir}")

    # Step 6: Clean up intermediate DOT / temp files to save Colab disk space
    if cleanup_dots:
        shutil.rmtree(dot_dir, ignore_errors=True)
        shutil.rmtree(Path(jcfg["work_dir"]), ignore_errors=True)
        if drive_cache_dir is not None:
            for s_name in ("train", "val", "test"):
                tar_p = drive_cache_dir / f"{s_name}_dots.tar.gz"
                if tar_p.exists():
                    tar_p.unlink()
        print("[Cleanup] Deleted intermediate .c, .bin, and .dot files.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batched Joern CPG -> PyG pipeline.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--no-drive-cache", action="store_true")
    parser.add_argument("--keep-dots", action="store_true")
    args = parser.parse_args()
    run_joern_to_pyg(
        load_config(args.config),
        use_drive_cache=not args.no_drive_cache,
        cleanup_dots=not args.keep_dots,
    )


if __name__ == "__main__":
    main()
