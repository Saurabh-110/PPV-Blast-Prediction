"""
Streamlit Real-Time Safety Intelligence Dashboard
===================================================
Interactive blast PPV prediction dashboard with:
  - Tab 1: Prediction & DGMS Compliance
  - Tab 2: SHAP Explainability
  - Tab 3: Safety Zone Chart
  - Tab 4: Multi-Output & Optimizer
  - Tab 5: Custom Dataset Analysis

Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import joblib
import os
import sys
from io import StringIO

sys.path.insert(0, os.path.dirname(__file__))
from src.utils import (MODELS_DIR, DATA_DIR, FEATURES, CMRI_K, CMRI_ALPHA,
                        cmri_ppv, NAVY, ORANGE)

# ─── Page Config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Blast PPV Predictor | IIT Kharagpur Mining",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Professional CSS Styling ──────────────────────────────────────
st.markdown("""
<style>
    :root {
        --bg-color: #ffffff;
        --text-color: #2c2c2c;
        --header-color: #1a3a5c;
        --accent-color: #e8722a;
        --card-bg: linear-gradient(135deg, #1a3a5c, #2c5f8a);
        --card-text: #ffffff;
        --border-color: #cccccc;
        --input-bg: #f9f9f9;
        --input-border: #cccccc;
    }
    
    * { color: var(--text-color); }
    
    body { 
        background-color: var(--bg-color);
        color: var(--text-color);
    }
    
    .main-header { 
        color: #0d2543; 
        font-weight: 700; 
        font-size: 2.2rem;
        border-bottom: 3px solid var(--accent-color); 
        padding-bottom: 12px;
        animation: slideInDown 0.6s ease-out;
    }
    
    .metric-card { 
        background: var(--card-bg);
        padding: 20px; 
        border-radius: 12px; 
        color: var(--card-text);
        text-align: center; 
        margin: 8px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
        animation: fadeIn 0.5s ease-out;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
    }
    
    .metric-val { 
        font-size: 2.2rem; 
        font-weight: 700;
        color: #ffffff;
        animation: slideInUp 0.6s ease-out;
    }
    
    .metric-lbl { 
        font-size: 0.9rem; 
        color: #e8e8e8;
        margin-top: 8px;
        font-weight: 500;
    }
    
    .safe-badge { 
        padding: 6px 14px; 
        border-radius: 20px; 
        font-weight: bold;
        display: inline-block; 
        font-size: 0.95rem;
        animation: fadeIn 0.5s ease-out;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }
    
    .badge-safe { background: #28a745; color: white; }
    .badge-marginal { background: #ffc107; color: #1a1a1a; }
    .badge-exceeds { background: #dc3545; color: white; }
    
    .footer { 
        text-align: center; 
        padding: 30px 20px; 
        background-color: #f0f0f0;
        color: #2c3e50;
        border-top: 2px solid var(--accent-color); 
        margin-top: 60px; 
        font-size: 0.9rem;
        border-radius: 8px;
        line-height: 1.8;
    }
    
    .footer strong {
        color: #1a3a5c;
        font-weight: 600;
    }
    
    .section-header {
        color: #0d2543;
        font-weight: 700;
        font-size: 1.15rem;
        border-left: 4px solid var(--accent-color);
        padding-left: 12px;
        margin: 20px 0 15px 0;
    }
    
    .parameter-box {
        background: var(--input-bg);
        border: 1px solid var(--input-border);
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        color: #2c2c2c;
    }
    
    .recommendation-box {
        background: linear-gradient(135deg, rgba(88, 166, 255, 0.08), rgba(232, 114, 42, 0.08));
        border-left: 4px solid var(--accent-color);
        padding: 15px;
        border-radius: 6px;
        margin: 10px 0;
        color: #2c2c2c;
        animation: slideInLeft 0.5s ease-out;
        font-weight: 500;
    }
    
    .recommendation-box strong {
        color: #0d2543;
        font-weight: 700;
    }
    
    @keyframes slideInDown {
        from { transform: translateY(-20px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    @keyframes slideInUp {
        from { transform: translateY(10px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    @keyframes slideInLeft {
        from { transform: translateX(-20px); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Models ─────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    model_files = {
        "XGBoost": "XGBoost.pkl",
        "Random Forest": "Random_Forest.pkl",
        "Linear Regression": "Linear_Regression.pkl",
        "SVR": "SVR.pkl",
        "ANN (MLP)": "ANN_MLP.pkl",
    }
    for name, fname in model_files.items():
        path = MODELS_DIR / fname
        if path.exists():
            models[name] = joblib.load(path)

    scaler = None
    sp = MODELS_DIR / "scaler.pkl"
    if sp.exists():
        scaler = joblib.load(sp)

    explainer = None
    ep = MODELS_DIR / "shap_explainer.pkl"
    if ep.exists():
        explainer = joblib.load(ep)

    mo_model = None
    mp = MODELS_DIR / "MultiOutput_RF.pkl"
    if mp.exists():
        mo_model = joblib.load(mp)

    perf = None
    pp = os.path.join(os.path.dirname(__file__), "results", "model_performance.csv")
    if os.path.exists(pp):
        perf = pd.read_csv(pp)

    return models, scaler, explainer, mo_model, perf

models, scaler, explainer, mo_model, perf_df = load_models()



# ─── Sidebar: Blast Parameters ──────────────────────────────────────
st.sidebar.markdown('<div class="section-header">⚒️ Blast Parameters</div>', 
                    unsafe_allow_html=True)
st.sidebar.markdown("---")

Q = st.sidebar.slider("Max Charge per Delay (kg)", 50, 600, 200, 10)
D = st.sidebar.slider("Distance (m)", 50, 1500, 500, 10)
burden = st.sidebar.slider("Burden (m)", 2.5, 5.0, 3.5, 0.1)
spacing = st.sidebar.slider("Spacing (m)", 3.0, 6.5, 4.5, 0.1)
hole_depth = st.sidebar.slider("Hole Depth (m)", 4.0, 12.0, 8.0, 0.5)
n_holes = st.sidebar.slider("Number of Holes", 1, 8, 4)
stemming = st.sidebar.slider("Stemming Length (m)", 1.5, 4.5, 3.0, 0.1)
rock_density = st.sidebar.slider("Rock Density (g/cc)", 1.80, 2.80, 2.30, 0.05)

st.sidebar.markdown("---")
model_choice = st.sidebar.selectbox("Model Selection", 
                                     list(models.keys()) if models else ["XGBoost"])

# Computed features (used across all tabs)
SD = D / np.sqrt(Q)
features = np.array([[Q, D, burden, spacing, hole_depth, n_holes,
                       stemming, rock_density, SD]])

# ─── Header ──────────────────────────────────────────────────────────
st.markdown('<p class="main-header">⚒️ Blast PPV Safety Intelligence Dashboard</p>',
            unsafe_allow_html=True)
st.markdown("*Machine Learning-Based Prediction | IIT Kharagpur Mining Engineering | Prof. D. Chakravarty*")
st.markdown("---")

# ─── Prediction ──────────────────────────────────────────────────────
ppv_pred = 0.0
if model_choice in models:
    model = models[model_choice]
    log_ppv = model.predict(features)[0]
    ppv_pred = max(np.expm1(log_ppv), 0.1)

ppv_cmri = cmri_ppv(D, Q)
model_r2 = 0.98
if perf_df is not None:
    row = perf_df[perf_df["Model"] == model_choice]
    if len(row) > 0:
        model_r2 = row.iloc[0]["R2"]

# ─── Tabs ────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Prediction & Compliance",
    "🔍 SHAP Analysis",
    "🛡️ Safety Zones",
    "⚡ Optimizer",
    "📤 Custom Dataset"
])

# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — Prediction & DGMS Compliance
# ═══════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">📈 Real-Time Prediction Metrics</div>', 
                unsafe_allow_html=True)
    
    # Metric cards with animation
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{ppv_pred:.2f}</div>
            <div class="metric-lbl">Predicted PPV (mm/s)</div></div>""",
            unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{ppv_cmri:.2f}</div>
            <div class="metric-lbl">CMRI PPV (mm/s)</div></div>""",
            unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{SD:.1f}</div>
            <div class="metric-lbl">Scaled Distance</div></div>""",
            unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{model_r2:.4f}</div>
            <div class="metric-lbl">Model R²</div></div>""",
            unsafe_allow_html=True)

    st.markdown('<div class="section-header">✅ DGMS Compliance Check</div>', 
                unsafe_allow_html=True)
    dgms = {"Residential (Kutcha)": 5.0, "Industrial / RCC": 10.0,
            "Heritage / Sensitive": 25.0}
    cols = st.columns(3)
    for col, (struct, limit) in zip(cols, dgms.items()):
        with col:
            if ppv_pred <= limit * 0.8:
                badge = f'<span class="safe-badge badge-safe">✓ SAFE ({ppv_pred:.1f} ≤ {limit})</span>'
            elif ppv_pred <= limit:
                badge = f'<span class="safe-badge badge-marginal">⚠ MARGINAL</span>'
            else:
                badge = f'<span class="safe-badge badge-exceeds">✗ EXCEEDS ({ppv_pred:.1f} > {limit})</span>'
            st.markdown(f"**{struct}**<br>{badge}", unsafe_allow_html=True)

    # Safe distances table
    st.markdown('<div class="section-header">📏 Minimum Safe Distances</div>', 
                unsafe_allow_html=True)
    from src.utils import CMRI_K, CMRI_ALPHA
    def safe_dist(q, lim):
        sd_lim = (lim / CMRI_K) ** (-1.0 / CMRI_ALPHA)
        return round(np.sqrt(q) * sd_lim, 1)
    charges = [100, 200, 300, 400, 500]
    sd_rows = []
    for q in charges:
        sd_rows.append({"Charge (kg)": q,
                        "Residential (5 mm/s)": f"{safe_dist(q, 5)} m",
                        "Industrial (10 mm/s)": f"{safe_dist(q, 10)} m",
                        "Sensitive (25 mm/s)": f"{safe_dist(q, 25)} m"})
    st.dataframe(pd.DataFrame(sd_rows), hide_index=True, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — SHAP Explainability
# ═══════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">🔍 Feature Impact Analysis</div>', 
                unsafe_allow_html=True)
    try:
        if explainer is not None and model_choice == "XGBoost":
            shap_vals = explainer.shap_values(features)[0]
            shap_df = pd.DataFrame({
                "Feature": FEATURES,
                "SHAP Value": shap_vals
            }).sort_values("SHAP Value", key=abs, ascending=True)

            fig = go.Figure(go.Bar(
                x=shap_df["SHAP Value"],
                y=shap_df["Feature"],
                orientation='h',
                marker_color=[ORANGE if v > 0 else '#4393c3'
                              for v in shap_df["SHAP Value"]]
            ))
            fig.update_layout(
                title="Feature Contributions to PPV Prediction",
                xaxis_title="SHAP Value (impact magnitude)",
                height=450, 
                template="plotly_white",
                hovermode="y unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            top_feat = shap_df.iloc[-1]
            direction = "increases" if top_feat["SHAP Value"] > 0 else "decreases"
            st.markdown(f"""<div class="recommendation-box">
                <strong>🎯 Key Factor:</strong> <em>{top_feat['Feature']}</em> {direction} 
                the PPV prediction most strongly (SHAP = {top_feat['SHAP Value']:.4f})
            </div>""", unsafe_allow_html=True)
        else:
            st.warning("⚠️ SHAP analysis available for XGBoost model only. Please select XGBoost from the sidebar.")
    except Exception as e:
        st.error(f"Error in SHAP computation: {e}")

# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — Safety Zone Chart
# ═══════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">📊 PPV Attenuation & Safety Analysis</div>', 
                unsafe_allow_html=True)
    distances = np.linspace(50, 1500, 300)

    fig = go.Figure()
    for q, color in [(100, '#1b9e77'), (300, '#d95f02'), (500, '#7570b3')]:
        ppv_vals = cmri_ppv(distances, q)
        fig.add_trace(go.Scatter(x=distances, y=ppv_vals, mode='lines',
                                  name=f'Charge: {q} kg', line=dict(width=2.5, color=color)))

    # DGMS limits
    for lim, name, clr, dash in [(5, "Residential Limit", "red", "dash"),
                                   (10, "Industrial Limit", "orange", "dot"),
                                   (25, "Sensitive Structure Limit", "darkred", "dashdot")]:
        fig.add_hline(y=lim, line=dict(color=clr, dash=dash, width=1.5),
                      annotation_text=f"{name}: {lim} mm/s")

    # Current position
    fig.add_vline(x=D, line=dict(color="grey", dash="dash", width=1),
                  annotation_text=f"Current: {D}m")
    fig.add_trace(go.Scatter(x=[D], y=[ppv_pred], mode='markers',
                              marker=dict(size=14, color=ORANGE, symbol='star',
                                          line=dict(width=2, color='white')),
                              name=f'Current Position ({ppv_pred:.1f} mm/s)'))

    fig.update_layout(
        title="Distance vs PPV — DGMS Safety Classification",
        xaxis_title="Distance from Blast (m)", 
        yaxis_title="Peak Particle Velocity (mm/s)",
        yaxis=dict(range=[0, 80]), 
        height=500, 
        template="plotly_white",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — Multi-Output & Optimizer
# ═══════════════════════════════════════════════════════════════════════
with tab4:
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-header">📤 Multi-Output Predictions</div>', 
                    unsafe_allow_html=True)
        if mo_model is not None:
            mo_input = np.array([[Q, D, burden, spacing, hole_depth,
                                   n_holes, stemming, rock_density, SD]])
            mo_pred = mo_model.predict(mo_input)[0]

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.metric("PPV", f"{mo_pred[0]:.2f} mm/s")
            with mc2:
                st.metric("Frequency", f"{mo_pred[1]:.1f} Hz")
            with mc3:
                st.metric("Duration", f"{mo_pred[2]:.0f} ms")

            if mo_pred[1] < 8:
                cat = "LOW FREQ — Maximum structural damage potential"
                color = "🔴"
            elif mo_pred[1] < 25:
                cat = "MID FREQ — Moderate damage potential"
                color = "🟡"
            else:
                cat = "HIGH FREQ — Minimal damage potential"
                color = "🟢"
            st.markdown(f"""<div class="recommendation-box">
                {color} <strong>Frequency Category:</strong> {cat}
            </div>""", unsafe_allow_html=True)
        else:
            st.warning("Multi-output model not found. Please run the pipeline first.")

    with col_right:
        st.markdown('<div class="section-header">⚙️ Blast Design Optimizer</div>', 
                    unsafe_allow_html=True)
        target_limit = st.selectbox("Select Target PPV Limit (mm/s)", [5, 10, 15, 25])
        
        # Max allowable charge at current distance
        sd_lim = (target_limit / CMRI_K) ** (-1.0 / CMRI_ALPHA)
        max_q = (D / sd_lim) ** 2
        
        delta_status = "✓ OK" if Q <= max_q else "✗ REDUCE CHARGE"
        st.metric("Max Allowable Charge", f"{max_q:.0f} kg", delta=delta_status)

        st.markdown('<div class="section-header">💡 Design Recommendations</div>', 
                    unsafe_allow_html=True)
        if ppv_pred > target_limit:
            st.markdown(f"""<div class="recommendation-box">
                <strong>⚠️ Current Design EXCEEDS {target_limit} mm/s limit</strong><br><br>
                <strong>✓ Recommendations:</strong><br>
                1️⃣ <strong>Reduce charge per delay</strong> to ≤ {max_q:.0f} kg<br>
                2️⃣ <strong>Increase stemming</strong> from {stemming}m to {min(stemming+0.5, 4.5):.1f}m<br>
                3️⃣ <strong>Increase distance</strong> beyond {D}m from sensitive structures<br>
                4️⃣ <strong>Optimize hole spacing</strong> — reduce simultaneous firings<br>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="recommendation-box" style="background: linear-gradient(135deg, rgba(40, 167, 69, 0.1), rgba(40, 167, 69, 0.05));">
                <strong>✓ Current design is COMPLIANT</strong><br>
                Your blast design meets the {target_limit} mm/s safety standard.
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 5 — Custom Dataset Analysis
# ═══════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">📤 Custom Mine Dataset Analysis</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="recommendation-box">
    <strong>📋 Feature Requirements:</strong><br>
    Your CSV file must contain these columns:<br>
    <code>Max_Charge_kg, Distance_m, Burden_m, Spacing_m, Hole_Depth_m, Num_Holes, Stemming_m, Rock_Density_g_cc</code><br>
    <strong>Optional:</strong> Include a <code>PPV_mm_s</code> column to compare predictions with actual values.
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV file from your mine survey", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Read the uploaded dataset
            custom_df = pd.read_csv(uploaded_file)
            st.markdown('<div class="section-header">✓ Dataset Loaded Successfully</div>', 
                        unsafe_allow_html=True)
            
            # Display dataset info
            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("Total Records", f"{len(custom_df)}")
            with col_info2:
                st.metric("Features", f"{len(custom_df.columns)}")
            with col_info3:
                st.metric("Data Quality", f"✓ Valid" if len(custom_df) > 0 else "✗ Empty")
            
            # Show data preview
            with st.expander("👁️ Preview Data", expanded=False):
                st.dataframe(custom_df.head(10), use_container_width=True)
            
            # Validate required columns
            required_cols = ["Max_Charge_kg", "Distance_m", "Burden_m", "Spacing_m", 
                           "Hole_Depth_m", "Num_Holes", "Stemming_m", "Rock_Density_g_cc"]
            has_ppv = "PPV_mm_s" in custom_df.columns
            
            missing_cols = [col for col in required_cols if col not in custom_df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
            else:
                st.markdown('<div class="section-header">📊 Batch Predictions</div>', 
                            unsafe_allow_html=True)
                
                if st.button("🔮 Generate Predictions", use_container_width=True):
                    with st.spinner("Processing dataset..."):
                        predictions = []
                        
                        for idx, row in custom_df.iterrows():
                            Q = row["Max_Charge_kg"]
                            D = row["Distance_m"]
                            burden = row["Burden_m"]
                            spacing = row["Spacing_m"]
                            hole_depth = row["Hole_Depth_m"]
                            n_holes = row["Num_Holes"]
                            stemming = row["Stemming_m"]
                            rock_density = row["Rock_Density_g_cc"]
                            
                            SD = D / np.sqrt(Q)
                            feat = np.array([[Q, D, burden, spacing, hole_depth, 
                                            n_holes, stemming, rock_density, SD]])
                            
                            if model_choice in models:
                                model = models[model_choice]
                                log_ppv = model.predict(feat)[0]
                                ppv_pred = max(np.expm1(log_ppv), 0.1)
                            else:
                                ppv_pred = 0.0
                            
                            ppv_cmri = cmri_ppv(D, Q)
                            
                            # DGMS classification
                            if ppv_pred <= 5 * 0.8:
                                dgms_class = "Residential Safe"
                            elif ppv_pred <= 5:
                                dgms_class = "Residential Marginal"
                            elif ppv_pred <= 10 * 0.8:
                                dgms_class = "Industrial Safe"
                            elif ppv_pred <= 10:
                                dgms_class = "Industrial Marginal"
                            elif ppv_pred <= 25:
                                dgms_class = "Sensitive Marginal"
                            else:
                                dgms_class = "Sensitive Exceeds"
                            
                            predictions.append({
                                "Record_ID": idx + 1,
                                "Distance_m": D,
                                "Charge_kg": Q,
                                "Predicted_PPV_mm_s": ppv_pred,
                                "CMRI_PPV_mm_s": ppv_cmri,
                                "DGMS_Classification": dgms_class
                            })
                        
                        pred_df = pd.DataFrame(predictions)
                        
                        # Add actual vs predicted comparison if available
                        if has_ppv:
                            pred_df["Actual_PPV_mm_s"] = custom_df["PPV_mm_s"].values
                            pred_df["Error_mm_s"] = abs(pred_df["Predicted_PPV_mm_s"] - pred_df["Actual_PPV_mm_s"])
                            pred_df["Error_Percent"] = (pred_df["Error_mm_s"] / pred_df["Actual_PPV_mm_s"] * 100).round(2)
                        
                        st.markdown('<div class="section-header">📈 Prediction Results</div>', 
                                    unsafe_allow_html=True)
                        st.dataframe(pred_df, use_container_width=True, hide_index=True)
                        
                        # Statistics
                        st.markdown('<div class="section-header">📊 Statistical Summary</div>', 
                                    unsafe_allow_html=True)
                        
                        stat_cols = st.columns(4)
                        with stat_cols[0]:
                            st.metric("Mean Predicted PPV", 
                                    f"{pred_df['Predicted_PPV_mm_s'].mean():.2f} mm/s")
                        with stat_cols[1]:
                            st.metric("Max Predicted PPV", 
                                    f"{pred_df['Predicted_PPV_mm_s'].max():.2f} mm/s")
                        with stat_cols[2]:
                            safe_count = len(pred_df[pred_df["DGMS_Classification"].str.contains("Safe")])
                            st.metric("Safe Records", f"{safe_count}/{len(pred_df)}")
                        with stat_cols[3]:
                            exceeds_count = len(pred_df[pred_df["DGMS_Classification"].str.contains("Exceeds")])
                            st.metric("Exceeds Limit", f"{exceeds_count}/{len(pred_df)}")
                        
                        # Visualization
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=pred_df["Distance_m"],
                            y=pred_df["Predicted_PPV_mm_s"],
                            mode='markers',
                            name='Predicted PPV',
                            marker=dict(size=8, color=pred_df["Predicted_PPV_mm_s"], 
                                       colorscale='Viridis', showscale=True)
                        ))
                        
                        # Add DGMS limits
                        fig.add_hline(y=5, line=dict(color="red", dash="dash"), 
                                     annotation_text="Residential Limit")
                        fig.add_hline(y=10, line=dict(color="orange", dash="dot"), 
                                     annotation_text="Industrial Limit")
                        fig.add_hline(y=25, line=dict(color="darkred", dash="dashdot"), 
                                     annotation_text="Sensitive Limit")
                        
                        fig.update_layout(
                            title="Custom Dataset — PPV Distribution",
                            xaxis_title="Distance (m)",
                            yaxis_title="Predicted PPV (mm/s)",
                            height=450,
                            template="plotly_white",
                            hovermode="closest"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Download results
                        csv_data = pred_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv_data,
                            file_name="ppv_predictions_results.csv",
                            mime="text/csv"
                        )
                        
                        st.success("✓ Analysis complete! Download your results above.")
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
    else:
        st.info("👆 Upload a CSV file to begin batch analysis of your mine dataset.")

# ─── Footer ──────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <strong>M.Tech Thesis Project</strong> | Department of Mining Engineering, IIT Kharagpur<br>
    <strong>Research Supervisor:</strong> Prof. Debashish Chakravarty<br>
    <strong>Inspired by:</strong> BCCL Maheshpur Colliery Blast Vibration Study
</div>
""", unsafe_allow_html=True)
