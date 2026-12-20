# C/C++ Vulnerability Detection — Graph Transformer + Code Transformer Ensemble

A **Google Colab-first**, leakage-free C/C++ vulnerability detection pipeline trained on a balanced **12,000-function Big-Vul subset** (6,000 vulnerable + 6,000 safe).

> **Local laptop friendly:** Zero datasets downloaded, zero Joern CPG runs, and zero model training on your CPU laptop. Only clean Python code, configs, a `< 1 MB` bundle zip (`code_vul_colab_bundle.zip`), the ready-to-run `colab_pipeline.ipynb`, and lightweight local inference (`predict.py` / `app.py`).

## Architecture & Leakage Safeguards

1. **Clean Balanced 12k Big-Vul Splits (`src/prepare_dataset.py`)**
   - Dynamically probes available HuggingFace Big-Vul IDs (`bstee615/bigvul` primary + fallbacks) and logs the exact schema.
   - Deduplicates with canonical whitespace-insensitive SHA-256 hashes **before** splitting; drops conflicting-label duplicates.
   - Stratified split: `train` (9,000), `val` (1,500), `test` (1,500) with **asserted zero cross-split overlap** and consistent `function_id` (`func_000000`–`func_011999`).
2. **Batched Joern CPG Pipeline (`src/run_joern_pipeline.py`, `joern/export_cpg.sc`, `src/dot_parser.py`)**
   - Installs OpenJDK 17 + Joern CLI in Colab.
   - Automatically skips `ossdataflow` for oversized functions (`>20 KB`) and enforces process-tree kill timeouts.
   - Safe `re.MULTILINE` start-of-line DOT parser with quote-aware bracket scanning so `CODE="..."` containing brackets/semicolons/`->` never misparses edges as `UNKNOWN` nodes.
   - Builds `vocab.json` and z-score scalers **strictly on `train` only**.
   - Builds PyG `Data` objects: `[N, 33]` node features (`17` node types + `10` node code token IDs + `6` security/syntax flags), bidirectional edges (`5` forward + `5` reverse = `10`), non-zero `32`-dim `graph_vec`, Head+Tail `512` `seq_tokens`, `32`-dim `code_vec`, `y`, `func_id`.
   - Deletes intermediate `.c`/`.bin`/`.dot` files immediately and caches consolidated `.pt` graphs to Google Drive.
3. **Independent Multi-Modal Models + Calibrated Ensemble**
   - **Code Transformer (`src/train_code_transformer.py`)**: Fine-tunes `microsoft/unixcoder-base` (optional `microsoft/graphcodebert-base`) with whitespace normalization, Head+Tail 512 truncation, FP16 AMP.
   - **Independent Dual-Stream Graph Transformer (`src/train_graph_transformer.py`)**: `hidden_dim=256`, `num_layers=4`, `patience=10`, up to `40` epochs on `[N, 33]` bidirectional CPGs + built-in `CodeSequenceEncoder` + `graph_vec` + `code_vec` (NO UniXcoder embeddings fed in!).
   - **ML Baseline (`src/train_ml_baseline.py`)**: `LogisticRegression` + `HistGradientBoostingClassifier` on `train`-fit TF-IDF + `code_vec` + `graph_vec`.
   - **Calibrated Stacking (`src/ensemble.py`)**: Fits Logistic Regression stacking weights & F1-optimal threshold **strictly on `val`**, runs single-shot evaluation **once on `test`**, saves comparison table, confusion matrix, ROC/PR curves, and `colab_outputs.zip` to Google Drive.
4. **Local Inference & Demo (`predict.py`, `app.py`)**
   - Loads `best_graph_transformer.pt`, `vocab.json`, `scalers.json`, `graph_config.json`, plus optional `ml_baseline.joblib`, `ensemble_meta.json`, and `unixcoder_best/`.
   - Auto-uses local Joern if installed; otherwise runs in lightweight syntax-graph fallback mode on CPU.

## Quick Start on Google Colab

1. Upload **`colab_pipeline.ipynb`** to Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Run the cells top-to-bottom. When Cell 3 asks, upload **`code_vul_colab_bundle.zip`** (or place it in `MyDrive/code_vul_project/code_vul_colab_bundle.zip`).
3. Outputs are automatically cached & saved to `MyDrive/code_vul_project/outputs/colab_outputs.zip` (plus `unixcoder_best/`).

## Quick Start Locally (After Colab Finishes)

```powershell
# 1. Unzip colab_outputs.zip into downloaded_outputs/
Expand-Archive -Path colab_outputs.zip -DestinationPath downloaded_outputs

# 2. Install lightweight local deps (CPU)
pip install -r requirements_local.txt

# 3. Run CLI prediction
python predict.py --file path\to\sample.c

# 4. Launch Streamlit demo app
streamlit run app.py
```

## Rebuild the Code-Only Bundle

```powershell
python scripts/build_bundle.py
python -m unittest discover -s tests -v
```
