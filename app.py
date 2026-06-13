"""
app.py — SIA Streamlit Web App
Support Integrity Auditor — Priority Mismatch Dashboard
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from src.classifier import build_features
from src.dossier_generator import generate_dossier

# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SIA — Support Integrity Auditor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIORITY_NUMERIC = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
SEVERITY_LABELS = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}
PRIORITY_COLORS = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#f97316", "Critical": "#ef4444"}
MISMATCH_COLORS = {"Hidden Crisis": "#ef4444", "False Alarm": "#f59e0b", "Consistent": "#22c55e"}


# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "models" / "sia_model.pkl"
    if not model_path.exists():
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_precomputed():
    base = Path(__file__).parent / "outputs"
    pseudo_path = base / "pseudo_labeled_data.csv"
    metrics_path = base / "metrics.json"
    dossiers_path = base / "sample_dossiers.json"
    df = pd.read_csv(pseudo_path) if pseudo_path.exists() else None
    metrics = json.load(open(metrics_path)) if metrics_path.exists() else {}
    dossiers = json.load(open(dossiers_path)) if dossiers_path.exists() else []
    return df, metrics, dossiers


def infer_severity_from_score(score: float) -> str:
    if score < 0.25:   return "Low"
    elif score < 0.50: return "Medium"
    elif score < 0.75: return "High"
    else:              return "Critical"


def predict_ticket(ticket: dict, artefacts: dict) -> dict:
    df = pd.DataFrame([ticket])
    X, _, _, _ = build_features(df, tfidf_model=artefacts["tfidf_model"], fit=False)
    pred = artefacts["clf"].predict(X)[0]
    prob = artefacts["clf"].predict_proba(X)[0][1]
    inferred = infer_severity_from_score(float(prob))
    assigned_num = PRIORITY_NUMERIC.get(ticket.get("Priority_Level", "Medium"), 2)
    inferred_num = PRIORITY_NUMERIC.get(inferred, 2)
    delta = inferred_num - assigned_num
    mismatch_type = "Hidden Crisis" if delta > 0 else ("False Alarm" if delta < 0 else "Consistent")
    row = pd.Series({**ticket,
                     "inferred_severity": inferred,
                     "mismatch_label": int(pred),
                     "mismatch_type": mismatch_type,
                     "severity_delta": delta,
                     "Resolution_Time_Hours": ticket.get("Resolution_Time_Hours", 30),
                     "Issue_Category": ticket.get("Issue_Category", "Technical"),
                     "Ticket_Channel": ticket.get("Ticket_Channel", "Email"),
                     "Ticket_ID": ticket.get("Ticket_ID", "MANUAL-001"),
                     })
    dossier = generate_dossier(row, float(prob))
    return {"prediction": int(pred), "confidence": float(prob),
            "inferred_severity": inferred, "mismatch_type": mismatch_type,
            "severity_delta": delta, "dossier": dossier}


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {font-size:2.5rem; font-weight:800; color:#1e293b; margin-bottom:0.2rem}
    .sub-header {font-size:1rem; color:#64748b; margin-bottom:2rem}
    .metric-card {background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:1.2rem; text-align:center}
    .metric-value {font-size:2rem; font-weight:700; color:#1e293b}
    .metric-label {font-size:0.8rem; color:#64748b; text-transform:uppercase; letter-spacing:0.05em}
    .verdict-hidden {background:#fee2e2; border:2px solid #ef4444; border-radius:8px; padding:1rem}
    .verdict-false {background:#fef3c7; border:2px solid #f59e0b; border-radius:8px; padding:1rem}
    .verdict-ok {background:#dcfce7; border:2px solid #22c55e; border-radius:8px; padding:1rem}
    .dossier-box {background:#0f172a; color:#e2e8f0; border-radius:8px; padding:1.2rem; font-family:monospace; font-size:0.78rem; overflow-x:auto}
    .badge {display:inline-block; padding:0.2rem 0.6rem; border-radius:9999px; font-size:0.75rem; font-weight:600}
    .stTabs [data-baseweb="tab"] {font-size:0.95rem; font-weight:600}
    div[data-testid="stMetricValue"] {font-size:1.8rem}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 SIA")
    st.markdown("**Support Integrity Auditor**")
    st.markdown("*MARS Open Projects 2026*")
    st.divider()
    page = st.radio("Navigate", ["📊 Dashboard", "🎫 Single Ticket", "📁 Batch Upload"])
    st.divider()

    artefacts = load_model()
    if artefacts:
        st.success("✅ Model loaded")
        m = artefacts.get("metrics", {})
        st.markdown(f"**Accuracy:** {m.get('accuracy',0)*100:.1f}%")
        st.markdown(f"**Macro F1:** {m.get('macro_f1',0):.3f}")
    else:
        st.error("❌ Model not found. Run train_pipeline.py first.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.markdown('<div class="main-header">Priority Mismatch Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Real-time overview of support ticket integrity analysis</div>', unsafe_allow_html=True)

    df, metrics, sample_dossiers = load_precomputed()

    if df is None:
        st.warning("No pre-computed data found. Please run `train_pipeline.py` first.")
        st.stop()

    # ── KPI Row ──────────────────────────────────────────────────────────────
    total = len(df)
    n_mismatch = int((df["mismatch_label"] == 1).sum())
    n_hidden = int((df["mismatch_type"] == "Hidden Crisis").sum())
    n_false  = int((df["mismatch_type"] == "False Alarm").sum())
    n_consistent = int((df["mismatch_type"] == "Consistent").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Tickets", f"{total:,}")
    with c2:
        st.metric("Mismatched", f"{n_mismatch:,}", f"{n_mismatch/total*100:.1f}%")
    with c3:
        st.metric("🚨 Hidden Crisis", f"{n_hidden:,}", delta=None)
    with c4:
        st.metric("⚠️ False Alarm", f"{n_false:,}", delta=None)
    with c5:
        st.metric("✅ Consistent", f"{n_consistent:,}", delta=None)

    st.divider()

    # ── Model Metrics ─────────────────────────────────────────────────────────
    if metrics:
        st.subheader("Model Performance")
        mc1, mc2, mc3, mc4 = st.columns(4)
        def threshold_color(val, threshold):
            return "normal" if val >= threshold else "inverse"
        with mc1:
            st.metric("Accuracy", f"{metrics.get('accuracy',0)*100:.2f}%",
                      delta="✅ ≥83%" if metrics.get('accuracy',0) >= 0.83 else "❌ <83%")
        with mc2:
            st.metric("Macro F1", f"{metrics.get('macro_f1',0):.4f}",
                      delta="✅ ≥0.82" if metrics.get('macro_f1',0) >= 0.82 else "❌ <0.82")
        with mc3:
            st.metric("Recall — Consistent", f"{metrics.get('recall_consistent',0):.4f}",
                      delta="✅ ≥0.78" if metrics.get('recall_consistent',0) >= 0.78 else "❌")
        with mc4:
            st.metric("Recall — Mismatch", f"{metrics.get('recall_mismatch',0):.4f}",
                      delta="✅ ≥0.78" if metrics.get('recall_mismatch',0) >= 0.78 else "❌")

    st.divider()

    # ── Charts Row ────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Mismatch Distribution")
        counts = df["mismatch_type"].value_counts().reset_index()
        counts.columns = ["Mismatch Type", "Count"]
        fig = px.pie(counts, values="Count", names="Mismatch Type",
                     color="Mismatch Type",
                     color_discrete_map=MISMATCH_COLORS,
                     hole=0.45)
        fig.update_layout(margin=dict(t=10, b=10), height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Assigned vs Inferred Severity")
        assigned_counts = df["Priority_Level"].value_counts().rename("Assigned")
        inferred_counts = df["inferred_severity"].value_counts().rename("Inferred")
        compare_df = pd.DataFrame({"Assigned": assigned_counts, "Inferred": inferred_counts}).fillna(0)
        fig2 = go.Figure()
        for col_name, color in [("Assigned", "#6366f1"), ("Inferred", "#f59e0b")]:
            if col_name in compare_df.columns:
                fig2.add_trace(go.Bar(name=col_name, x=compare_df.index,
                                      y=compare_df[col_name], marker_color=color))
        fig2.update_layout(barmode="group", height=300, margin=dict(t=10, b=10),
                           xaxis_categoryorder="array",
                           xaxis_categoryarray=["Low", "Medium", "High", "Critical"])
        st.plotly_chart(fig2, use_container_width=True)

    # ── Severity Delta Heatmap ────────────────────────────────────────────────
    st.subheader("Severity Delta Heatmap — by Category & Channel")
    if "Issue_Category" in df.columns and "Ticket_Channel" in df.columns and "severity_delta" in df.columns:
        heatmap_data = df.groupby(["Issue_Category", "Ticket_Channel"])["severity_delta"].mean().unstack()
        fig3 = px.imshow(
            heatmap_data,
            color_continuous_scale="RdYlGn_r",
            aspect="auto",
            title="",
            labels=dict(color="Avg Severity Delta"),
        )
        fig3.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig3, use_container_width=True)

    # ── Mismatch by Channel ───────────────────────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Mismatch Rate by Channel")
        if "Ticket_Channel" in df.columns:
            ch_data = df.groupby("Ticket_Channel")["mismatch_label"].mean().reset_index()
            ch_data.columns = ["Channel", "Mismatch Rate"]
            fig4 = px.bar(ch_data, x="Channel", y="Mismatch Rate",
                          color="Mismatch Rate", color_continuous_scale="Reds")
            fig4.update_layout(height=280, margin=dict(t=10, b=10))
            st.plotly_chart(fig4, use_container_width=True)

    with col4:
        st.subheader("Top Mismatch Categories")
        if "Issue_Category" in df.columns:
            cat_data = df[df["mismatch_label"] == 1]["mismatch_type"].value_counts().reset_index()
            cat_data.columns = ["Type", "Count"]
            fig5 = px.bar(cat_data, x="Count", y="Type", orientation="h",
                          color="Type", color_discrete_map=MISMATCH_COLORS)
            fig5.update_layout(height=280, margin=dict(t=10, b=10), showlegend=False)
            st.plotly_chart(fig5, use_container_width=True)

    # ── Signal Agreement ──────────────────────────────────────────────────────
    if metrics.get("signal_agreement"):
        st.info(f"📊 **Pseudo-Label Signal Agreement (NLP vs Resolution-Time):** {metrics['signal_agreement']:.4f} — measures consistency between the two primary signals used to generate mismatch labels.")

    # ── Sample Dossiers ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("Sample Evidence Dossiers")
    if sample_dossiers:
        for i, d in enumerate(sample_dossiers[:3]):
            mtype = d.get("mismatch_type", "Consistent")
            emoji = "🚨" if mtype == "Hidden Crisis" else "⚠️"
            with st.expander(f"{emoji} {d['ticket_id']} — {mtype} | {d['assigned_priority']} → {d['inferred_severity']}"):
                st.json(d)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: SINGLE TICKET
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎫 Single Ticket":
    st.markdown('<div class="main-header">Single Ticket Auditor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Analyse any support ticket for priority mismatch in real-time</div>', unsafe_allow_html=True)

    if not artefacts:
        st.error("Model not loaded. Run train_pipeline.py first.")
        st.stop()

    with st.form("ticket_form"):
        col1, col2 = st.columns(2)
        with col1:
            ticket_id   = st.text_input("Ticket ID", value="TKT-DEMO-001")
            subject     = st.text_input("Ticket Subject", value="System crash — cannot access account")
            priority    = st.selectbox("Assigned Priority", ["Low", "Medium", "High", "Critical"], index=1)
            channel     = st.selectbox("Ticket Channel", ["Chat", "Email", "Web Form"])
        with col2:
            category       = st.selectbox("Issue Category", ["Technical", "Billing", "Account", "General Inquiry", "Fraud"])
            resolution_time = st.number_input("Resolution Time (hours)", min_value=1, max_value=120, value=48)
            customer_email  = st.text_input("Customer Email (optional)", value="customer@example.com")

        description = st.text_area(
            "Ticket Description",
            value="The system crashed immediately after I tried to log in. I have been locked out for 3 days now and this is completely unacceptable. I run a business and I am losing money every hour. Please escalate this IMMEDIATELY.",
            height=120,
        )
        submit = st.form_submit_button("🔍 Analyse Ticket", use_container_width=True)

    if submit:
        ticket = {
            "Ticket_ID": ticket_id,
            "Ticket_Subject": subject,
            "Ticket_Description": description,
            "Priority_Level": priority,
            "Ticket_Channel": channel,
            "Issue_Category": category,
            "Resolution_Time_Hours": resolution_time,
            "Customer_Email": customer_email,
        }
        with st.spinner("Analysing ticket …"):
            result = predict_ticket(ticket, artefacts)

        # Verdict banner
        mtype = result["mismatch_type"]
        conf = result["confidence"]
        inferred = result["inferred_severity"]

        if mtype == "Hidden Crisis":
            st.markdown(f"""
            <div class="verdict-hidden">
            <h3>🚨 HIDDEN CRISIS DETECTED</h3>
            <p>Assigned <strong>{priority}</strong> → Inferred <strong>{inferred}</strong> &nbsp;|&nbsp;
            Confidence: <strong>{conf*100:.1f}%</strong> &nbsp;|&nbsp; Severity Δ: <strong>+{result['severity_delta']}</strong></p>
            </div>""", unsafe_allow_html=True)
        elif mtype == "False Alarm":
            st.markdown(f"""
            <div class="verdict-false">
            <h3>⚠️ FALSE ALARM DETECTED</h3>
            <p>Assigned <strong>{priority}</strong> → Inferred <strong>{inferred}</strong> &nbsp;|&nbsp;
            Confidence: <strong>{conf*100:.1f}%</strong> &nbsp;|&nbsp; Severity Δ: <strong>{result['severity_delta']}</strong></p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="verdict-ok">
            <h3>✅ PRIORITY CONSISTENT</h3>
            <p>Assigned <strong>{priority}</strong> aligns with inferred severity <strong>{inferred}</strong> &nbsp;|&nbsp;
            Confidence: <strong>{conf*100:.1f}%</strong></p>
            </div>""", unsafe_allow_html=True)

        st.divider()

        # Evidence Dossier
        st.subheader("Evidence Dossier")
        col_a, col_b = st.columns([3, 2])
        with col_a:
            st.markdown("**Constraint Analysis**")
            st.info(result["dossier"]["constraint_analysis"])
            st.markdown("**Feature Evidence**")
            for ev in result["dossier"]["feature_evidence"]:
                with st.expander(f"📌 Signal: `{ev['signal']}`"):
                    for k, v in ev.items():
                        st.markdown(f"**{k}:** {v}")
        with col_b:
            st.markdown("**Full JSON Dossier**")
            st.markdown(f'<div class="dossier-box">{json.dumps(result["dossier"], indent=2)}</div>', unsafe_allow_html=True)

        # Confidence gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=conf * 100,
            title={"text": "Mismatch Confidence"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": "#ef4444" if mtype == "Hidden Crisis" else "#f59e0b" if mtype == "False Alarm" else "#22c55e"},
                   "steps": [{"range": [0, 50], "color": "#dcfce7"},
                              {"range": [50, 80], "color": "#fef3c7"},
                              {"range": [80, 100], "color": "#fee2e2"}],
                   "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 83}}
        ))
        fig.update_layout(height=250, margin=dict(t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: BATCH UPLOAD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📁 Batch Upload":
    st.markdown('<div class="main-header">Batch Ticket Audit</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a CSV file to audit multiple tickets at once</div>', unsafe_allow_html=True)

    if not artefacts:
        st.error("Model not loaded. Run train_pipeline.py first.")
        st.stop()

    st.markdown("**Required columns:** `Ticket_ID`, `Ticket_Subject`, `Ticket_Description`, `Priority_Level`, `Ticket_Channel`, `Issue_Category`, `Resolution_Time_Hours`")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_up = pd.read_csv(uploaded)
        st.success(f"Loaded {len(df_up):,} tickets")
        st.dataframe(df_up.head(5))

        if st.button("🚀 Run Audit", use_container_width=True):
            with st.spinner("Auditing …"):
                X, _, _, _ = build_features(df_up, tfidf_model=artefacts["tfidf_model"], fit=False)
                preds = artefacts["clf"].predict(X)
                probs = artefacts["clf"].predict_proba(X)[:, 1]

                df_up = df_up.copy()
                df_up["is_mismatch"] = preds
                df_up["confidence"] = probs.round(4)
                df_up["inferred_severity"] = [infer_severity_from_score(p) for p in probs]
                assigned_num = df_up["Priority_Level"].map(PRIORITY_NUMERIC).fillna(2)
                inferred_num = df_up["inferred_severity"].map(PRIORITY_NUMERIC).fillna(2)
                df_up["severity_delta"] = (inferred_num - assigned_num).astype(int)
                df_up["mismatch_type"] = np.where(
                    df_up["severity_delta"] > 0, "Hidden Crisis",
                    np.where(df_up["severity_delta"] < 0, "False Alarm", "Consistent")
                )

            # Summary metrics
            total = len(df_up)
            n_mis = int(preds.sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Tickets Audited", total)
            c2.metric("Mismatched", n_mis, f"{n_mis/total*100:.1f}%")
            c3.metric("Avg Confidence", f"{probs[preds==1].mean()*100:.1f}%" if n_mis > 0 else "N/A")

            # Results table
            st.subheader("Results")
            display_cols = ["Ticket_ID", "Priority_Level", "inferred_severity",
                            "mismatch_type", "confidence", "severity_delta"]
            display_cols = [c for c in display_cols if c in df_up.columns]
            result_df = df_up[display_cols].copy()

            def color_mtype(val):
                colors = {"Hidden Crisis": "background-color:#fee2e2",
                          "False Alarm": "background-color:#fef3c7",
                          "Consistent": "background-color:#dcfce7"}
                return colors.get(val, "")

            styled = result_df.style.map(color_mtype, subset=["mismatch_type"])
            st.dataframe(styled, use_container_width=True)

            # Distribution chart
            mtype_counts = df_up["mismatch_type"].value_counts().reset_index()
            mtype_counts.columns = ["Type", "Count"]
            fig = px.bar(mtype_counts, x="Type", y="Count", color="Type",
                         color_discrete_map=MISMATCH_COLORS, title="Mismatch Distribution")
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)

            # Download button
            csv_out = result_df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Results CSV",
                data=csv_out,
                file_name="sia_audit_results.csv",
                mime="text/csv",
                use_container_width=True,
            )

            # Generate dossiers for mismatches
            st.subheader("Evidence Dossiers (Mismatched Tickets)")
            mismatch_rows = df_up[df_up["is_mismatch"] == 1].head(10)
            for _, row in mismatch_rows.iterrows():
                conf_val = float(row.get("confidence", 0.5))
                dossier = generate_dossier(row, conf_val)
                mtype = dossier.get("mismatch_type", "")
                emoji = "🚨" if mtype == "Hidden Crisis" else "⚠️"
                with st.expander(f"{emoji} {dossier['ticket_id']} — {mtype} | {dossier['assigned_priority']} → {dossier['inferred_severity']}"):
                    st.json(dossier)
