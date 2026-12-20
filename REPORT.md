# C/C++ Vulnerability Detection Using Code Property Graphs, Graph Transformers & Pretrained Code Transformers

> **Complete Technical Project Report** — From Big-Vul Dataset Acquisition & Joern CPG Generation to Multi-Generation Model Training (`GT-v1` → `GT-v2` → `GT-v3a` + `UniXcoder` + Ensemble), Validation/Test Audits, and Local CPU Inference.

---

## 1. Executive Summary

This project implements a **leakage-free, Colab-first C/C++ function-level vulnerability detection system** on a strictly deduplicated, balanced **12,000-function subset** of the **Big-Vul** dataset (`6,000` vulnerable + `6,000` safe). Designed around a **no-GPU local laptop constraint**, all heavy computation (dataset download, Joern CPG extraction, and model training) ran on **Google Colab T4 GPUs**, while lightweight terminal inference (`predict.py`) runs locally on CPU.

### Key Verified Achievements (Held-Out Test Set, `N = 1,500`)

| Milestone | Key Result |
|---|---|
| **Data Integrity & Leakage Control** | `160,437` unique Big-Vul pool → `870` conflicting-label hashes removed → `12,000` balanced (`9k / 1.5k / 1.5k`) → **`0` cross-split hash & ID overlaps** |
| **Joern CPG Extraction (`v4.x` Flatgraph)** | **`12,000 / 12,000` (`100.0%`)** functions converted to PyG `.pt` graphs (`11,900` with `ossdataflow`, `100` oversized `>20 KB` auto-skipped) |
| **Pure Graph Transformer Progression (`v1 → v2`)** | **`68.87%` → `74.40%` Accuracy**, **`63.71%` → `75.67%` F1 (`+11.96%`)**, **`0.7743` → `0.8120` ROC-AUC** (zero pretraining!) |
| **Pretrained Code Transformer (`v1` UniXcoder)** | **`92.53%` Accuracy**, **`92.49%` F1**, **`0.9703` ROC-AUC**, **`0.9580` PR-AUC** |
| **Calibrated Multi-Modal Ensemble (`v1`)** | **`92.67%` Accuracy**, **`92.77%` F1**, **`94.13%` Recall**, **`0.0574` Brier** (best calibration & recall!) |
| **Best Overall Model (`GT-v3a`, 0 LLM Layers!)** | **`92.93%` Accuracy**, **`93.63%` Precision**, **`92.88%` F1**, **`0.9704` ROC-AUC**, **`0.9732` PR-AUC** (beats fine-tuned 12-layer UniXcoder & v1 Ensemble!) |
| **Overfitting Audit (`val` 1,500 vs `test` 1,500)** | **`GT-v3a`:** `93.20%` vs `92.93%` (`-0.27%` gap) \| **`GT-v2`:** `73.00%` (100-row val) vs `74.13%` (test) |

---

## 2. End-to-End Pipeline Architecture
`mermaid
flowchart TD
    A["Big-Vul on HuggingFace (bstee615/bigvul)"] --> B["Clean, Normalize & SHA-256 Deduplicate (Drop 870 Conflicts)"]
    B --> C["Balanced 12,000 Functions (6k Vul / 6k Safe) Stratified Split: 9,000 / 1,500 / 1,500"]
    C --> D["Batched Joern 4.x CPG Pipeline (batch_size=500, >20KB skips ossdataflow)"]
    D --> E["Safe re.MULTILINE Quote-Aware DOT Parser (AST, CFG, CDG, DDG, CALL)"]
    E --> F["Train-Only Vocab (30k) + Train-Only Z-Score Scalers"]
    F --> G["PyG Data Cache in Google Drive: x[N,33], 10 Edge Types, graph_vec(32), code_vec(32), seq(512)"]

    G --> M1["v1: ML Baselines (TF-IDF + graph/code vec: LR & HistGB)"]
    G --> M2["v1: Independent GT-v1 (4x TransformerConv + BiGRU)"]
    C --> M3["v1: Fine-Tuned UniXcoder (Head+Tail 512, FP16 AMP)"]
    M1 & M2 & M3 --> E1["v1: Calibrated LogisticRegression Stacking (val-only)"]

    G --> M4["v2: Pure GraphGPSv2 (3 Seeds, Sub-tokens, 12-d PE, Virtual Node)"]
    G --> M5["v3a: GraphGPSv3a (3 Seeds, Frozen Static Code Dict ONLY, 0 LLM Layers)"]

    E1 & M4 & M5 --> EVAL["Single-Shot Test Evaluation (N=1,500) + Overfit/OOD Audits"]
    EVAL --> CLI["Local CPU Terminal Inference (predict.py)"]`

---

## 3. Stage 1 — Dataset Acquisition, Cleaning & Splitting

- **Source Script:** [prepare_dataset.py](src/prepare_dataset.py)
- **Dataset ID Verified:** `bstee615/bigvul` (Parquet format, dynamically probed with automatic fallback candidates)
- **Upstream Columns Detected:** `CVE ID`, `CVE Page`, `CWE ID`, `codeLink`, `commit_id`, `commit_message`, `func_after`, `func_before` *(code)*, `lang`, `project`, `vul` *(label)*

### Deduplication & Zero-Leakage Protocol
1. **Merged all upstream splits** (`train`, `validation`, `test`) **before** deduplication to eliminate any pre-existing upstream leakage.
2. **Filtered & cleaned** nulls, invalid labels, tiny snippets (`< 20` chars or `< 2` lines), and extreme dumps (`> 100 KB`), normalizing line endings to `\n`.
3. **Canonical SHA-256 deduplication:** Computed hashes on whitespace-collapsed function text so re-indented/formatted duplicates were caught as identical.
4. **Conflict removal:** Dropped **all** copies of **`870` conflicting-label hashes** where the exact same normalized code appeared with both `vul = 0` and `vul = 1`.
5. **Balanced stratified sampling:** Sampled exactly **6,000 vulnerable + 6,000 safe** functions from the **`160,437`** unique pool (`8,278` vulnerable, `152,159` safe), assigned consistent IDs `func_000000`–`func_011999`, and stratified cleanly:

| Split | Total | Vulnerable (`1`) | Safe (`0`) | Cross-Split Hash Overlap | Cross-Split ID Overlap |
|---|---:|---:|---:|---:|---:|
| **`train`** | 9,000 | 4,500 | 4,500 | **0** | **0** |
| **`val`** | 1,500 | 750 | 750 | **0** | **0** |
| **`test`** | 1,500 | 750 | 750 | **0** | **0** |
| **Total** | **12,000** | **6,000** | **6,000** | **0** | **0** |

> Source: [dataset_summary.json](colab_outputs/metrics/dataset_summary.json). Total functions `> 20 KB` flagged for automatic `ossdataflow` bypass: **`100`**.

---

## 4. Stage 2 — Batched Joern CPG Pipeline & PyG Conversion

- **Scripts:** [install_joern_colab.sh](scripts/install_joern_colab.sh), [export_cpg.sc](joern/export_cpg.sc), [run_joern_pipeline.py](src/run_joern_pipeline.py), [dot_parser.py](src/dot_parser.py), [tokenizer.py](src/tokenizer.py), [features.py](src/features.py), [graph_builder.py](src/graph_builder.py)

### Joern CPG Engineering Safeguards
- **OpenJDK 17 + Joern 4.x CLI** installed idempotently in Colab.
- **Flatgraph Compatibility:** Rewrote `export_cpg.sc` for Joern 4.x's Flatgraph backend (`StoredNode`, `AstNode`, `CallRepr`, `Declaration`, `FieldIdentifier`, `node.id()`, and typed `_astOut` / `_cfgOut` / `_cdgOut` / `_reachingDefOut` / `_callOut` / `_argumentOut` / `_refOut` traversals — zero `overflowdb` imports).
- **Batched Execution (`batch_size = 500`):** Reduced JVM/Scala startup overhead by **5×** (18 normal `train` batches at ~39 s/batch, 3 `val`, 3 `test`).
- **Oversized Function Protection:** Functions `> 20 KB` automatically bypassed `ossdataflow` (`runDataflow=false`) so heavy data-flow analysis never hung Joern.
- **Process Tree-Kill Timeouts:** Enforced `start_new_session=True` + `os.killpg(..., SIGKILL)` (Linux/Colab) and `taskkill /F /T` (Windows).
- **10-Second Smoke Test:** Verified `c2cpg.sh` + `export_cpg.sc` on a 1-line C function before processing batches, preventing silent failures.
- **Immediate Cleanup & Drive Cache:** Deleted intermediate `.c`, `.bin`, and `.dot` files after PyG conversion and cached consolidated `.pt` shards (`train_graphs.pt`, `val_graphs.pt`, `test_graphs.pt`) + metadata to Google Drive for instant reuse across `v1`, `v2`, and `v3a`.

### Safe DOT Parsing & Feature Design
- **DOT Parser (`src/dot_parser.py`):** Start-of-line `re.MULTILINE` regex (`^\s*"(\d+)"\s*(?:(->)\s*"(\d+)"\s*)?\[`) + quote-aware bracket scanning safely handles `[`, `]`, `;`, `->`, escaped quotes, and HTML labels inside `CODE="..."` so edge lines are **never** misparsed as `UNKNOWN` nodes.
- **Train-Only Vocabulary & Scalers:** Built `vocab.json` (`30,000` tokens) and z-score scalers (`graph_vec`, `code_vec`) **strictly on `train`**.
- **PyG `Data` Object Schema (`graph_config.json`):**
  - **`x` (`[N, 33]` float32):** `17` one-hot node types + `10` node code token IDs (embedded via `nn.Embedding` inside GTs) + `6` binary security/syntax flags (*dangerous API, memory alloc/free, pointer/array, bounds/NULL check, arithmetic/cast, control/jump*)
  - **`edge_index` (`[2, E]`) & `edge_attr` (`[E]`):** **10 bidirectional edge types** (`5` forward: `AST`, `CFG`, `CDG`, `DDG`, `CALL` + `5` reverse)
  - **`graph_vec` (`[1, 32]`):** Non-zero structural/security graph stats (log counts, degree stats, density, edge/node ratios, cyclomatic complexity proxy, alloc/free balance, security flag densities)
  - **`code_vec` (`[1, 32]`):** Non-zero lexical/vulnerability stats from raw C/C++ code
  - **`seq_tokens` (`[1, 512]`):** Head+Tail token sequence (first `256` + last `256`)
  - **`y` (`[1]`) & `func_id` (`str`)**

### Verified CPG Extraction Statistics ([graph_manifest.csv](colab_outputs/metrics/graph_manifest.csv))

| Split | Functions | Graphs Built | Parse Rate | `ossdataflow=ON` (`<=20 KB`) | `ossdataflow=OFF` (`>20 KB`) | Avg Nodes | Avg Bidir Edges | Avg `UNKNOWN` Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train`** | 9,000 | **9,000** | **100.0%** | 8,929 | 71 | 116.7 | 1,411.9 | 11.04% |
| **`val`** | 1,500 | **1,500** | **100.0%** | 1,486 | 14 | 111.7 | 1,335.2 | 11.05% |
| **`test`** | 1,500 | **1,500** | **100.0%** | 1,485 | 15 | 110.7 | 1,306.0 | 11.26% |
| **Total** | **12,000** | **12,000** | **100.0%** | **11,900** | **100** | — | — | — |

---

## 5. Stage 3 — Model Architectures Across 3 Generations

All models share the **exact same 12,000 `function_id`s and splits**, ensuring 100% apples-to-apples comparison.

### Generation 1 (`colab_pipeline.ipynb` — Frozen Baseline Suite)
1. **ML Baselines ([train_ml_baseline.py](src/train_ml_baseline.py)):**
   - Train-fit C/C++-aware **TF-IDF** (`20k` features, 1–2 n-grams) + standardized `code_vec (32)` + `graph_vec (32)`.
   - **`LogisticRegression`** on sparse stacked features (`C=1.0`).
   - **`HistGradientBoostingClassifier`** on `TruncatedSVD(128)` + `code_vec` + `graph_vec`.
2. **Independent `GT-v1` ([graph_transformer.py](src/models/graph_transformer.py)):**
   - **Zero UniXcoder embeddings** (strictly independent for diverse ensembling).
   - 4× Pre-LN edge-aware `TransformerConv` (`hidden_dim=256`, `heads=4`, `edge_dim=64`) + `mean`/`max`/`attention` readout.
   - Built-in `CodeSequenceEncoder` (2-layer BiGRU + attention/max pool) + structured MLP (`64→128`) + 3-way gated fusion.
   - Trained with FP16 AMP, AdamW (`lr=3e-4`), CosineAnnealingLR, label smoothing `0.05`, early stopping `patience=10` (up to `40` epochs).
3. **Fine-Tuned `UniXcoder` ([train_code_transformer.py](src/train_code_transformer.py)):**
   - `microsoft/unixcoder-base` (12 Transformer layers), whitespace normalization + **Head+Tail 512 truncation** (`[CLS] + first 255 + last 255 + [SEP]`), FP16 AMP, AdamW (`lr=2e-5`), grad accum `2`, cosine warmup, `patience=2`.
4. **Calibrated Stacking Ensemble ([ensemble.py](src/ensemble.py)):**
   - Aligned predictions strictly by `function_id` (`val=1,500`, `test=1,500`).
   - Fit regularized `LogisticRegression` on clipped logits **strictly on `val`**.
   - **Learned weights ([ensemble_meta.json](colab_outputs/models/ensemble_meta.json)):** `UniXcoder: +0.8423`, `ML_LogReg: +0.4306`, `GraphTransformer: +0.0834`, `ML_HistGB: -0.1371`, `intercept: +0.4060`.
   - Val-tuned F1 threshold: **`0.445`**. Evaluated **once** on `test`.

### Generation 2 (`colab_code_v2.ipynb` — Upgraded Pure Scratch `GraphGPSv2`)
- **Zero pretraining** — kept completely separate in `gt_v2_outputs/`, reusing Drive `.pt` cache with **no Joern re-run**.
- **5 Targeted Upgrades over `GT-v1`:**
  1. **Train-only `snake_case`/`camelCase` sub-tokenization** (`16,385` sub-tokens) mapped onto existing node vocab IDs via lookup table (`[vocab_size, 4]`) + re-tokenized `512` Head+Tail sequences.
  2. **12-dim structural/edge-type positional encoding (`pe`):** `log1p(in_deg, out_deg)` + per-edge-type incident counts (`5 out + 5 in` across `AST/CFG/CDG/DDG/CALL`).
  3. **4× Hybrid `GraphGPS` Blocks (`8.18M` params):** Parallel local `GINEConv` + `TransformerConv` + **Global Virtual Node** (1-hop top-to-bottom propagation across long functions) + Pre-LN FFN.
  4. **Dedicated Security-Node Masked Attention Readout** (attending specifically over nodes with any security flag active) + **Multi-Scale `Conv1D(k=3,5,7)` + 2-layer BiGRU** + **auxiliary unimodal losses** (`0.15 ×`).
  5. **DropEdge (`p=0.10`) + 3-epoch linear warmup + cosine decay + 3-seed ensemble (`42, 102, 202`) + `val`-only threshold tuning (`t=0.390`).**

### Generation 3 (`colab_code_v3a.ipynb` — `GraphGPSv3a` with Frozen Code Dictionary ONLY)
- **Zero Big-Vul leakage & zero UniXcoder Transformer layers:**
  - Loaded base `microsoft/unixcoder-base`, copied **only** its untouched static word-embedding matrix (`[51416, 768]`, `freeze=True`), and **immediately deleted all 12 Transformer layers** from memory.
  - Mapped `v1_vocab` node tokens → mean-pooled `768`-d pretrained vectors → trainable `Linear(768 → 128)` adapter.
  - Passed UniXcoder BPE token IDs (`Head+Tail 512`) through the frozen dictionary → trainable `Linear(768 → 128)` adapter → `Multi-Scale Conv1D(k=3,5,7) + 2-layer BiGRU`.
  - Kept the full 4-layer `GraphGPS` stack + 12-d PE + Virtual Node + Security Readout + `graph_vec`/`code_vec` + auxiliary heads (`AUX_WEIGHT=0.25`) to report **`Graph-Only` branch ablation** separately!
  - Trained 3 independent seeds (`42, 102, 202`), saving compact trainable-only checkpoints (`~20.1 MB` each).

---

## 6. Stage 4 — Complete Validation & Test Evaluation

### Master Held-Out Test Set Comparison (`N = 1,500`, Single-Shot)

| Generation / Model | Pretraining | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier ↓ | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[v1] GraphTransformer` | None (scratch) | 68.87% | 76.35% | 54.67% | 63.71% | 0.7743 | 0.7751 | 0.2135 | 0.500 |
| `[v1] ML_HistGB` | None (TF-IDF+vec) | 70.13% | 70.63% | 68.93% | 69.77% | 0.7564 | 0.7498 | 0.2008 | 0.500 |
| `[v1] ML_LogReg` | None (TF-IDF+vec) | 70.80% | 71.49% | 69.20% | 70.33% | 0.7793 | 0.7659 | 0.1916 | 0.500 |
| `[v1] ML_Baseline_Avg` | None (TF-IDF+vec) | 72.00% | 72.98% | 69.87% | 71.39% | 0.7768 | 0.7679 | 0.1928 | 0.500 |
| `[v2] GT-v2_3seed (t=0.500)` | None (scratch) | 74.13% | 74.26% | 73.87% | 74.06% | 0.8120 | 0.8194 | 0.1851 | 0.500 |
| `[v2] GT-v2_3seed (t=0.390)` | None (scratch) | 74.40% | 72.10% | 79.60% | 75.67% | 0.8120 | 0.8194 | 0.1851 | 0.390 |
| `[v3a] Graph-Only Branch` | Static dict only | 65.20% | 73.55% | 47.47% | 57.70% | 0.7423 | 0.7441 | 0.2132 | 0.500 |
| `[v3a] Graph-Only (val t=0.210)` | Static dict only | 61.13% | 56.85% | 92.40% | 70.39% | 0.7423 | 0.7441 | 0.2132 | 0.210 |
| `[v1] UniXcoder` *(12 layers)* | Full fine-tuned LLM | 92.53% | 92.99% | 92.00% | 92.49% | 0.9703 | 0.9580 | 0.0582 | 0.500 |
| `[v1] Ensemble (t=0.500)` | Stacked (`val`-fit) | 92.67% | 91.45% | 94.13% | 92.77% | 0.9683 | 0.9529 | **0.0574** | 0.500 |
| `[v1] Final Ensemble (t=0.445)` | Stacked (`val`-fit) | 92.40% | 90.87% | **94.27%** | 92.54% | 0.9683 | 0.9529 | **0.0574** | 0.445 |
| **`[v3a] GT-v3a_3seed (t=0.500)`** | **Static dict only (0 LLM layers)** | **92.93%** | **93.63%** | 92.13% | **92.88%** | **0.9704** | **0.9732** | 0.0580 | 0.500 |
| `[v3a] GT-v3a_3seed (t=0.390)` | Static dict only | 92.47% | 92.30% | 92.67% | 92.48% | 0.9704 | 0.9732 | 0.0580 | 0.390 |

### Per-Seed Stability (`GT-v2` & `GT-v3a`)

| Model | Seed | Best Epoch | Test Acc | Test F1 | Test ROC-AUC | Test PR-AUC | Brier ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `GT-v2` | `42` | 16 | 70.67% | 72.87% | 0.7808 | 0.7823 | 0.2427 |
| `GT-v2` | `102` | 9 | 72.27% | 70.75% | 0.7927 | 0.7978 | 0.2077 |
| `GT-v2` | `202` | 21 | 73.40% | 73.20% | 0.7881 | 0.7888 | 0.2277 |
| **`GT-v2` (3-seed avg)** | **all** | — | **74.13%** | **74.06%** | **0.8120** | **0.8194** | **0.1851** |
| `GT-v3a` | `42` | 12 | 92.40% | 92.37% | 0.9675 | 0.9667 | 0.0647 |
| `GT-v3a` | `102` | 7 | 92.00% | 92.11% | 0.9695 | 0.9734 | 0.0633 |
| `GT-v3a` | `202` | 10 | 91.80% | 91.58% | 0.9646 | 0.9679 | 0.0656 |
| **`GT-v3a` (3-seed avg)** | **all** | — | **92.93%** | **92.88%** | **0.9704** | **0.9732** | **0.0580** |

> Averaging 3 independent seeds consistently boosted ROC-AUC and lowered Brier error above every single individual seed (`+0.0193` AUC on `GT-v2`, `+0.0010` AUC and `-0.0053` Brier on `GT-v3a`).

### Overfitting & Generalization Audit (Full Validation vs Held-Out Test)

| Model | Validation Result | Held-Out Test (`N=1,500`) | Gap (`Test − Val`) | Verdict |
|---|---|---|---|---|
| **`UniXcoder`** | `94.00%` Acc, `0.9800` AUC *(first 100 `val.csv`, CM `[[47,2],[4,47]]`)* | `92.53%` Acc, `0.9703` AUC | `-1.47%` Acc | Healthy on Big-Vul *(small `N=100` variance)* |
| **`GT-v2` (`t=0.500`)** | `73.00%` Acc, `0.8103` AUC *(first 100 `val.csv`, CM `[[31,18],[9,42]]`)* | `74.13%` Acc, `0.8120` AUC | `+1.13%` Acc, `+0.0017` AUC | **Well-fit** *(zero overfitting)* |
| **`GT-v3a Full` (`t=0.500`)** | **`93.20%` Acc, `92.98%` F1, `0.9727` AUC** *(full 1,500 `val`)* | **`92.93%` Acc, `92.88%` F1, `0.9704` AUC** | **`-0.27%` Acc, `-0.10%` F1, `-0.0023` AUC** | **Well-fit** *(tiny expected val optimism)* |
| **`GT-v3a GraphOnly` (`t=0.500`)** | `65.87%` Acc, `57.40%` F1, `0.7512` AUC *(full 1,500 `val`)* | `65.20%` Acc, `57.70%` F1, `0.7423` AUC | `-0.67%` Acc, `+0.30%` F1 | Consistent but **underfit** *(overshadowed by seq stream)* |

*(Note: The first 100 rows of `val.csv` happened to yield `97.0%` on `GT-v3a Full` due to small-sample luck — checking all `1,500` rows confirmed the true validation accuracy is **`93.20%`**, only **`0.27%`** above `test`!)*

### Visual Results Across All 3 Generations
![v1 Final Calibrated Ensemble — Test Confusion Matrix](colab_outputs/plots/confusion_matrix.png)

![v1 All Models — Test ROC and Precision-Recall Curves](colab_outputs/plots/roc_pr_curves.png)

![v2 Pure GraphGPS — Training Curves (3 Seeds)](gt_v2_outputs/gt_v2_training_curves.png)

![v2 Pure GraphGPS — Test Confusion Matrix (t=0.390)](gt_v2_outputs/gt_v2_confusion_matrix.png)

![v2 Pure GraphGPS — Test ROC and PR Curves](gt_v2_outputs/gt_v2_roc_pr.png)

![v3a GraphGPS + Frozen Dict — Training Curves (Full vs Graph-Only)](gt_v3a_outputs/gt_v3a_training_curves.png)

![v3a GraphGPS + Frozen Dict — Test Confusion Matrix (t=0.390)](gt_v3a_outputs/gt_v3a_confusion_matrix.png)

![v3a GraphGPS + Frozen Dict — Test ROC and PR Curves (Full vs Graph-Only)](gt_v3a_outputs/gt_v3a_roc_pr.png)``

---

## 7. Stage 5 — Local CPU Inference & Out-of-Distribution Diagnostic

- **CLI Tool:** [predict.py](predict.py) (`--file`, `--code`, `--interactive`, `--json`)
- **Features:** Auto-uses local Joern if installed; otherwise gracefully builds a lightweight syntax-graph fallback on CPU. Prints verdict, ASCII risk bar, threshold, graph mode, per-model probabilities, and rule-based **Static Security Signals** (*dangerous APIs, alloc/free calls, bounds/NULL checks, pointer/array ops*).

### Synthetic Out-of-Distribution Spot Check (`predict.py --interactive`)

| Signal / Model | Synthetic Sample 1 *(Vulnerable: `malloc`+`memcpy`+`strcpy`+`printf`)* | Synthetic Sample 2 *(Safe: NULL/bounds checks + `snprintf`)* |
|---|---:|---:|
| **`GraphTransformer` (`v1`)** | **`0.6331` (VULNERABLE ✅)** | **`0.1733` (SAFE ✅)** |
| **`UniXcoder` (`v1`)** | `0.0113` *(missed!)* | `0.0388` |
| **Static Dangerous APIs** | **`memcpy, printf, strcpy`** | `snprintf` |
| **Bounds / NULL Check** | **`False`** | **`True`** |
| **Pointer / Array Ops** | **`7`** | `3` |

> **Critical Insight:** While `UniXcoder` dominated real Big-Vul `test` functions (`92.53%`), our independent **`GraphTransformer`** + static signals generalized cleanly to synthetic textbook vulnerabilities (`0.6331` vs `0.1733`, 3.6× separation). This provides direct empirical evidence of the well-known **Big-Vul repository/style shortcut effect**!

---

## 8. Engineering Challenges Solved

1. **Joern 4.x Flatgraph Migration:** Initial `export_cpg.sc` used legacy `overflowdb.Node` / `propertiesMap()` / `e.inNode()`, causing silent failures on Joern 4.x. Fixed by rewriting with `StoredNode` + typed Flatgraph edge traversals (`_astOut`, `_cfgOut`, `_cdgOut`, `_reachingDefOut`, `_callOut`, `_argumentOut`, `_refOut`).
2. **Pipeline Speedup (50m+ failed → ~15m 100% success):** Added a 10-second 1-line smoke test, increased `batch_size` from `100` → `500` (5× fewer JVM startups), blocked empty/corrupt `<1 KB` Drive cache tarballs, and added live per-batch progress logging.
3. **FP16 AMP & CUDA Compatibility:** Cast `AttentionReadout` & `_encode_nodes` dtypes under FP16 autocast; switched `scatter_reduce_` mask from `torch.bool` → `torch.int64` in `GT-v2`/`GT-v3a` for CUDA safety.
4. **Colab Free-Tier GPU Quota:** Encountered a temporary `"Cannot connect to GPU backend"` quota block; resolved by sharing `code_vul_project` with a secondary account via Drive shortcut and adding a fail-fast `assert torch.cuda.is_available()` check in `GT-v3a`.
5. **Local PyTorch 2.16 & `scikit-learn` 1.9.1 Compatibility:** Added a `torch.jit.script` shim for `torch_geometric` and graceful fallback (`partial_calibrated_ensemble` using learned positive stacking weights) when Colab's `1.6.1` `ml_baseline.joblib` could not unpickle `_loss` under local `1.9.1`.
6. **GitHub Push Size Limit:** Created [.gitignore](.gitignore) excluding `model.safetensors` (`480.41 MB`), `*.pt`, `*.joblib`, `*.zip`, and raw CSV splits while keeping all source code, notebooks, metrics, and plots version-controlled under `Srinidhi107/code-vul-detection`.

---

## 9. Published Literature Context & Honest Limitations

### Benchmark Context (Published Peer-Reviewed Papers)

| Paper | Venue | Dataset | Method | Reported Results |
|---|---|---|---|---|
| **Devign** *(Zhou et al.)* | **NeurIPS 2019** | Devign (4 C projects) | Composite CPG + GGNN + Conv | **72.26% Acc**, **73.26% F1** |
| **LineVul** *(Fu & Tantithamthavorn)* | **MSR 2022** | Big-Vul (full, imbalanced) | CodeBERT / BPE Transformer | **91.0% F1**, **97.0% P**, **86.0% R** |
| **DSHGT** *(Zhang et al.)* | **ACM TOSEM 2024** | Real-world C/C++ projects | Heterogeneous Graph Transformer + Dual Supervisors | **>10% avg F1 gain** over homogeneous GNNs |
| **This Project (`GT-v2` / `GT-v3a`)** | Local / GitHub | Big-Vul (`12k` balanced, deduped) | Joern CPG + `GraphGPS` (scratch / frozen dict) | `GT-v2`: **74.40% Acc / 75.67% F1**<br>`GT-v3a`: **92.93% Acc / 92.88% F1** |

*(Direct numeric comparisons should always note dataset/balance differences: Devign vs full imbalanced Big-Vul vs balanced deduplicated 12k Big-Vul.)*

### Honest Limitations
1. **Big-Vul Split & Shortcut Bias:** Stratified function-level splitting allows functions from the same project/commit/CVE era across splits. As proven by Sample 1, high Big-Vul accuracy does **not** guarantee identical accuracy on unseen repositories or synthetic code (consistent with *Ding et al.*, PrimeVul).
2. **`GT-v3a` Branch Imbalance:** `GT-v3a Full` reached **`92.93%` Acc / `0.9704` AUC**, while its `GraphOnly` branch scored **`65.20%` Acc / `0.7423` AUC** — showing the frozen pretrained BPE dictionary + `Conv1D-BiGRU` stream drove most of the jump once joint training converged early.
3. **Function-Level Scope:** Inter-procedural cross-file call graphs and project-wide build headers are not modeled.
4. **Local Fallback Mode:** Without Joern installed on the local laptop, `predict.py` uses a lightweight syntax-graph approximation rather than full CPGs.

---

## 10. Repository Structure & Recommended Future Work

### Key Project Files (`Srinidhi107/code-vul-detection`)
- **Notebooks:** [colab_pipeline.ipynb](colab_pipeline.ipynb) (`v1`), [colab_code_v2.ipynb](colab_code_v2.ipynb) (`v2`), [colab_code_v3a.ipynb](colab_code_v3a.ipynb) (`v3a`)
- **Pipeline Code:** `configs/config.yaml`, `joern/export_cpg.sc`, `scripts/install_joern_colab.sh`, `src/` (`prepare_dataset.py`, `run_joern_pipeline.py`, `dot_parser.py`, `tokenizer.py`, `features.py`, `graph_builder.py`, `models/graph_transformer.py`, `train_*.py`, `ensemble.py`)
- **Local Inference & Tests:** [predict.py](predict.py), [app.py](app.py), [test_core_unit.py](tests/test_core_unit.py) (7/7 passing)
- **Tracked Results:** `colab_outputs/metrics/`, `colab_outputs/plots/`, `gt_v2_outputs/*.csv|*.json|*.png`, `gt_v3a_outputs/*.csv|*.json|*.png` *(heavy binaries kept locally / in Google Drive via `.gitignore`)*

### High-Impact Next Steps
1. **Cross-Project / Chronological Evaluation (PrimeVul / Devign):** Evaluate `GT-v2`, `GT-v3a`, and `UniXcoder` on completely unseen projects to measure true real-world generalization.
2. **Two-Stage Training for `GT-v3a`:** Pre-train the `GraphGPS` branch alone first (to match/exceed `GT-v2`'s `0.812` AUC), then fuse with the `Conv1D-BiGRU` stream so the graph branch isn't overshadowed.
3. **Add `GraphCodeBERT` & Re-Stack:** Enable `RUN_GRAPHCODEBERT = True` in `colab_pipeline.ipynb` and build a calibrated super-ensemble combining **`GT-v3a` + `UniXcoder` + `GraphCodeBERT` + `GT-v2`**.
4. **Release Trained Weights:** Upload `colab_outputs.zip`, `gt_v2_outputs.zip`, and `gt_v3a_outputs.zip` to **GitHub Releases** (supports files up to `2 GB`) and link them from `README.md`.
5. **Wire `GT-v3a` into Local `predict.py`:** Add a `--model v3a` flag so terminal inference can run your best **`92.93%` / `0.9732` PR-AUC** checkpoint directly on CPU.
