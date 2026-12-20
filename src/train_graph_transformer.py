"""Train Independent Dual-Stream Graph Transformer (`hidden_dim=256`, `num_layers=4`).

Uses:
- [N, 33] bidirectional CPG PyG Data objects from Joern pipeline
- Built-in CodeSequenceEncoder (train-only vocab.json)
- Train-only standardized `graph_vec` (32) + `code_vec` (32)
- Zero UniXcoder embeddings (strictly independent modality for diverse ensembling!)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.features import FeatureScaler
from src.models.graph_transformer import DualStreamGraphTransformer
from src.utils import compute_binary_metrics, load_config, load_json, save_json, set_seed


def _apply_scalers_to_graphs(graphs: List, g_scaler: FeatureScaler, c_scaler: FeatureScaler) -> List:
    out = []
    for d in graphs:
        dc = d.clone()
        g_np = g_scaler.transform(dc.graph_vec.numpy())
        c_np = c_scaler.transform(dc.code_vec.numpy())
        dc.graph_vec = torch.from_numpy(g_np).float()
        dc.code_vec = torch.from_numpy(c_np).float()
        out.append(dc)
    return out


@torch.no_grad()
def predict_graph_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_fp16: bool,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    model.eval()
    fids: List[str] = []
    ys: List[int] = []
    probs: List[float] = []

    for batch in loader:
        batch = batch.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16 and device.type == "cuda"):
            logits = model(batch)
        p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
        ys.extend(batch.y.view(-1).cpu().numpy().tolist())
        batch_fids = batch.func_id if isinstance(batch.func_id, (list, tuple)) else [batch.func_id]
        fids.extend([str(fid) for fid in batch_fids])

    return fids, np.asarray(ys, dtype=int), np.asarray(probs, dtype=np.float32)


def train_graph_transformer(cfg: Dict) -> Dict:
    set_seed(int(cfg["seed"]))
    gcfg = cfg["graph_transformer"]
    jcfg = cfg["joern"]

    graph_dir = Path(jcfg["graph_dir"])
    out_dir = Path(gcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(gcfg.get("fp16", True)) and device.type == "cuda"

    graph_meta = load_json(graph_dir / "graph_config.json")
    scalers_dict = load_json(graph_dir / "scalers.json")
    g_scaler = FeatureScaler.from_dict(scalers_dict["graph_vec"])
    c_scaler = FeatureScaler.from_dict(scalers_dict["code_vec"])

    print(f"[GraphTransformer] Loading PyG datasets from {graph_dir} ...")
    train_raw = torch.load(graph_dir / "train_graphs.pt", weights_only=False)
    val_raw = torch.load(graph_dir / "val_graphs.pt", weights_only=False)
    test_raw = torch.load(graph_dir / "test_graphs.pt", weights_only=False)

    train_graphs = _apply_scalers_to_graphs(train_raw, g_scaler, c_scaler)
    val_graphs = _apply_scalers_to_graphs(val_raw, g_scaler, c_scaler)
    test_graphs = _apply_scalers_to_graphs(test_raw, g_scaler, c_scaler)

    print(
        f"[GraphTransformer] Loaded train={len(train_graphs):,}, val={len(val_graphs):,}, test={len(test_graphs):,} "
        f"| device={device} (fp16={use_fp16})"
    )

    batch_size = int(gcfg["batch_size"])
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_graphs, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_graphs, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    model_kwargs = {
        "vocab_size": int(graph_meta["vocab_size"]),
        "num_node_types": int(graph_meta["num_node_types"]),
        "node_tok_len": int(graph_meta["node_tok_len"]),
        "num_security_flags": int(graph_meta["num_security_flags"]),
        "num_edge_types": int(graph_meta["num_edge_types"]),
        "graph_vec_dim": int(graph_meta["graph_vec_dim"]),
        "code_vec_dim": int(graph_meta["code_vec_dim"]),
        "hidden_dim": int(gcfg["hidden_dim"]),
        "num_layers": int(gcfg["num_layers"]),
        "num_heads": int(gcfg["num_heads"]),
        "edge_emb_dim": int(gcfg["edge_emb_dim"]),
        "token_emb_dim": int(gcfg["token_emb_dim"]),
        "seq_hidden_dim": int(gcfg["seq_hidden_dim"]),
        "struct_hidden_dim": int(gcfg["struct_hidden_dim"]),
        "dropout": float(gcfg["dropout"]),
        "num_classes": 2,
    }
    model = DualStreamGraphTransformer(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[GraphTransformer] Trainable parameters: {n_params:,}")

    epochs = int(gcfg["epochs"])
    patience = int(gcfg["patience"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(gcfg["learning_rate"]),
        weight_decay=float(gcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(gcfg.get("label_smoothing", 0.05)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[Dict] = []
    ckpt_path = out_dir / "best_graph_transformer.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"[GT] Epoch {epoch}/{epochs}", leave=False):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(batch)
                loss = criterion(logits, batch.y.view(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gcfg["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        scheduler.step()
        val_fids, val_y, val_p = predict_graph_loader(model, val_loader, device, use_fp16)
        val_metrics = compute_binary_metrics(val_y, val_p, threshold=0.5)
        score = val_metrics["roc_auc"] + 0.001 * val_metrics["f1"]

        rec = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(rec)
        print(
            f"  [GT] Epoch {epoch:02d}/{epochs}: loss={rec['train_loss']:.4f} | "
            f"val_auc={val_metrics['roc_auc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "graph_config": graph_meta,
                    "scalers": scalers_dict,
                    "best_epoch": best_epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
            pd.DataFrame({"function_id": val_fids, "label": val_y, "prob": val_p}).to_csv(
                out_dir / "val_probs.csv", index=False
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  [GT EarlyStopping] No improvement for {patience} epochs.")
                break

    # Reload best checkpoint and evaluate once on test
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_fids, test_y, test_p = predict_graph_loader(model, test_loader, device, use_fp16)
    test_metrics = compute_binary_metrics(test_y, test_p, threshold=0.5)
    pd.DataFrame({"function_id": test_fids, "label": test_y, "prob": test_p}).to_csv(
        out_dir / "test_probs.csv", index=False
    )

    summary = {
        "best_epoch": best_epoch,
        "num_params": n_params,
        "test_metrics_at_0_5": test_metrics,
        "history": history,
    }
    save_json(summary, out_dir / "train_summary.json")
    print(
        f"[GraphTransformer] DONE | best_epoch={best_epoch} | "
        f"TEST AUC={test_metrics['roc_auc']:.4f}, F1={test_metrics['f1']:.4f}, ACC={test_metrics['accuracy']:.4f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-Stream Graph Transformer.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    train_graph_transformer(load_config(args.config))


if __name__ == "__main__":
    main()
