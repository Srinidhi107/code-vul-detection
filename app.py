"""Lightweight Local Streamlit Demo App for C/C++ Vulnerability Detection.

Run locally (CPU only — no GPU required):
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from predict import VulnerabilityPredictor

SAMPLES = {
    "Buffer Overflow (strcpy)": """void copy_user_input(const char *input) {
    char buf[64];
    strcpy(buf, input);
    printf("Copied: %s\\n", buf);
}""",
    "Safe Bounded Copy (snprintf)": """int copy_user_input_safe(const char *input, char *dst, size_t dst_size) {
    if (input == NULL || dst == NULL || dst_size == 0) {
        return -1;
    }
    int n = snprintf(dst, dst_size, "%s", input);
    if (n < 0 || (size_t)n >= dst_size) {
        dst[dst_size - 1] = '\\0';
        return -1;
    }
    return 0;
}""",
    "Use-After-Free": """void process_item(struct Item *item, int flag) {
    if (flag) {
        free(item);
    }
    if (item != NULL) {
        item->count += 1;
        printf("%d\\n", item->count);
    }
}""",
    "Format String Vulnerability": """void log_msg(char *user_msg) {
    char header[32] = "[INFO] ";
    printf(user_msg);
}""",
}


@st.cache_resource(show_spinner="Loading trained model checkpoints...")
def load_predictor(model_dir: str) -> VulnerabilityPredictor:
    return VulnerabilityPredictor(model_dir=model_dir)


def main() -> None:
    st.set_page_config(page_title="C/C++ Vulnerability Detector", page_icon="🛡️", layout="wide")
    st.title("🛡️ C/C++ Vulnerability Detector")
    st.caption("Graph Transformer + Pretrained Code Transformer Ensemble (Big-Vul 12k)")

    with st.sidebar:
        st.header("Configuration")
        model_dir = st.text_input("Model directory", value="downloaded_outputs/models")
        use_joern = st.checkbox("Use local Joern CPG (if installed)", value=True)
        st.markdown("---")
        st.markdown(
            "**Expected files in model dir:**\n"
            "- `best_graph_transformer.pt`\n"
            "- `vocab.json`\n"
            "- `scalers.json`\n"
            "- `graph_config.json`\n"
            "- `ml_baseline.joblib` *(optional)*\n"
            "- `ensemble_meta.json` *(optional)*\n"
            "- `unixcoder_best/` *(optional)*"
        )

    model_path = Path(model_dir)
    if not (model_path / "best_graph_transformer.pt").exists() or not (model_path / "vocab.json").exists():
        st.warning(
            f"Trained checkpoints not found in `{model_dir}`. "
            "Run `colab_pipeline.ipynb` on Google Colab first, download `colab_outputs.zip`, "
            "and unzip it into `downloaded_outputs/`."
        )
        st.stop()

    predictor = load_predictor(model_dir)
    if predictor.joern_available:
        st.success("Joern CLI detected locally — Full CPG mode available.")
    else:
        st.info("Joern CLI not found locally — running in lightweight syntax-graph fallback mode (CPU friendly).")

    col_left, col_right = st.columns([1.2, 1.0])

    with col_left:
        sample_name = st.selectbox("Load example C/C++ function", ["Custom"] + list(SAMPLES.keys()))
        default_code = SAMPLES[sample_name] if sample_name != "Custom" else SAMPLES["Buffer Overflow (strcpy)"]
        code = st.text_area("Paste a C/C++ function:", value=default_code, height=300)
        analyze = st.button("🔍 Analyze Function", type="primary", use_container_width=True)

    with col_right:
        if analyze and code.strip():
            with st.spinner("Analyzing function..."):
                res = predictor.predict(code, use_joern=use_joern)

            prob = res["probability"]
            verdict = res["verdict"]
            if verdict == "VULNERABLE":
                st.error(f"### ⚠️ {verdict} — Risk Score: {prob:.1%}")
            else:
                st.success(f"### ✅ {verdict} — Risk Score: {prob:.1%}")

            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(
                f"Decision threshold: `{res['threshold']:.3f}` | "
                f"Source: `{res['decision_source']}` | "
                f"Graph mode: `{res['graph_mode']}` ({res['num_nodes']} nodes, {res['num_edges']} edges)"
            )

            st.subheader("Per-Model Probabilities")
            for m_name, m_prob in res["model_probs"].items():
                st.write(f"- **{m_name}**: `{m_prob:.4f}`")

            sig = res["security_signals"]
            st.subheader("Static Security Signals")
            st.write(f"- **Dangerous APIs**: `{sig['dangerous_calls'] or 'None'}`")
            st.write(f"- **Alloc Calls**: `{sig['alloc_calls'] or 'None'}`")
            st.write(f"- **Free Calls**: `{sig['free_calls'] or 'None'}`")
            st.write(f"- **Bounds/NULL Check Present**: `{sig['has_bounds_check']}`")
            st.write(f"- **Pointer/Array Ops**: `{sig['pointer_ops_count']}`")


if __name__ == "__main__":
    main()
