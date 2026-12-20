"""Fine-tune Pretrained Code Transformer (UniXcoder / GraphCodeBERT) with FP16 AMP.

Features:
- Whitespace normalization preserving block structure.
- Head+Tail 512-token truncation ([CLS] + first 255 + last 255 + [SEP]).
- FP16 mixed precision on Colab T4 GPU with gradient accumulation & clipping.
- Early stopping on validation ROC-AUC (tie-break: F1).
- Saves best checkpoint + val/test probability CSVs aligned by `function_id`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from src.tokenizer import head_tail_hf_ids
from src.utils import compute_binary_metrics, load_config, normalize_whitespace_for_transformer, save_json, set_seed


class CodeHeadTailDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        head_tokens: int = 255,
        tail_tokens: int = 255,
    ):
        self.func_ids = df["function_id"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        codes = [normalize_whitespace_for_transformer(c) for c in df["code"].astype(str).tolist()]

        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

        self.input_ids: List[List[int]] = []
        self.attention_masks: List[List[int]] = []

        # Batch tokenize without special tokens, then apply exact Head+Tail truncation
        enc = tokenizer(
            codes,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        for raw_ids in enc["input_ids"]:
            ids, mask = head_tail_hf_ids(
                raw_ids,
                cls_id=cls_id,
                sep_id=sep_id,
                pad_id=pad_id,
                max_length=max_length,
                head_tokens=head_tokens,
                tail_tokens=tail_tokens,
            )
            self.input_ids.append(ids)
            self.attention_masks.append(mask)

    def __len__(self) -> int:
        return len(self.func_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_masks[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "func_id": self.func_ids[idx],
        }


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device: torch.device, use_fp16: bool) -> Tuple[List[str], np.ndarray, np.ndarray]:
    model.eval()
    fids: List[str] = []
    probs: List[float] = []
    labels: List[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16 and device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
        labels.extend(batch["label"].numpy().tolist())
        fids.extend(batch["func_id"])

    return fids, np.asarray(labels, dtype=int), np.asarray(probs, dtype=np.float32)


def train_code_transformer(
    cfg: Dict,
    model_name: str | None = None,
    output_dir: str | None = None,
) -> Dict:
    set_seed(int(cfg["seed"]))
    tcfg = cfg["code_transformer"]
    dcfg = cfg["dataset"]

    model_name = model_name or tcfg["model_name"]
    out_dir = Path(output_dir or tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(tcfg.get("fp16", True)) and device.type == "cuda"

    print(f"[CodeTransformer] Training '{model_name}' on {device} (fp16={use_fp16})")

    data_dir = Path(dcfg["data_dir"])
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    max_len = int(tcfg["max_length"])
    head_t = int(tcfg["head_tokens"])
    tail_t = int(tcfg["tail_tokens"])

    print("[CodeTransformer] Tokenizing datasets with Head+Tail truncation...")
    train_ds = CodeHeadTailDataset(train_df, tokenizer, max_len, head_t, tail_t)
    val_ds = CodeHeadTailDataset(val_df, tokenizer, max_len, head_t, tail_t)
    test_ds = CodeHeadTailDataset(test_df, tokenizer, max_len, head_t, tail_t)

    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg["eval_batch_size"]), shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=int(tcfg["eval_batch_size"]), shuffle=False, num_workers=2, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    epochs = int(tcfg["epochs"])
    grad_accum = int(tcfg["grad_accum_steps"])
    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    warmup_steps = int(total_steps * float(tcfg["warmup_ratio"]))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_score = -1.0
    best_epoch = 0
    patience = int(tcfg.get("patience", 2))
    bad_epochs = 0
    history: List[Dict] = []
    best_ckpt_dir = out_dir / "best_model"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"[{model_name}] Epoch {epoch}/{epochs}")
        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels) / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / step:.4f}")

        val_fids, val_y, val_p = predict_loader(model, val_loader, device, use_fp16)
        val_metrics = compute_binary_metrics(val_y, val_p, threshold=0.5)
        score = val_metrics["roc_auc"] + 0.001 * val_metrics["f1"]

        rec = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(rec)
        print(
            f"  Epoch {epoch}: loss={rec['train_loss']:.4f} | "
            f"val_auc={val_metrics['roc_auc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            best_ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_ckpt_dir)
            tokenizer.save_pretrained(best_ckpt_dir)
            pd.DataFrame({"function_id": val_fids, "label": val_y, "prob": val_p}).to_csv(
                out_dir / "val_probs.csv", index=False
            )
            print(f"  -> Saved new best checkpoint to {best_ckpt_dir}")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  [EarlyStopping] No improvement for {patience} epochs.")
                break

    # Reload best model & evaluate once on test
    best_model = AutoModelForSequenceClassification.from_pretrained(best_ckpt_dir).to(device)
    test_fids, test_y, test_p = predict_loader(best_model, test_loader, device, use_fp16)
    test_metrics = compute_binary_metrics(test_y, test_p, threshold=0.5)
    pd.DataFrame({"function_id": test_fids, "label": test_y, "prob": test_p}).to_csv(
        out_dir / "test_probs.csv", index=False
    )

    summary = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "test_metrics_at_0_5": test_metrics,
        "history": history,
    }
    save_json(summary, out_dir / "train_summary.json")
    print(
        f"[CodeTransformer] DONE ({model_name}) | best_epoch={best_epoch} | "
        f"TEST AUC={test_metrics['roc_auc']:.4f}, F1={test_metrics['f1']:.4f}, ACC={test_metrics['accuracy']:.4f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune UniXcoder / GraphCodeBERT on Big-Vul 12k.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()
    train_code_transformer(load_config(args.config), model_name=args.model_name, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
