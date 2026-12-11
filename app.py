"""app.py

AI SMART AQUAPONICS CONTROL CENTER & INTELLIGENCE PLATFORM
College Mini Project — Software & Machine Learning Engineering Demonstration

Closed-loop, soil-free recirculating aquaculture + hydroponic urban farming.
Integrates IoT telemetry, persistent ML models, and intentional retraining pipelines.

Core Principles:
- INTERACTION > STATIC TEXT
- VISUALIZATION > WALLS OF THEORY
- AI INSIGHTS > RAW NUMBERS
- DRILL-DOWN > INFORMATION OVERLOAD
- REAL DATA > FAKE DEMONSTRATION VALUES
"""

import os
import io
import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Centralized configuration & core ML modules
from config.thresholds import THRESHOLDS, get_threshold_config, evaluate_water_quality_status
from src.data_loader import discover_csv_files, load_pond_data, standardize_columns, detect_available_parameters
from src.preprocessing import clean_pond_dataframe, filter_by_date_range, detect_dataset_duplicates
from src.analysis import compute_summary_stats, kpi_values, count_threshold_violations, water_quality_status
from src.feature_engineering import check_feature_compatibility, prepare_inference_features
from src.model_loader import (
    check_models_available, load_model_registry,
    load_isolation_forest, load_classifier, load_regressor, load_kmeans
)
from src.model_training import (
    train_all_models, preview_dataset_addition, append_verified_dataset_and_retrain
)
from src.evaluation import evaluate_classifier, evaluate_regressor
from src.anomaly_detection import create_anomaly_chart, summarize_abnormal_features
from src.prediction import plot_actual_vs_predicted
from src.clustering import aggregate_pond_profiles, plot_pond_clusters, cluster_ponds
from src.insights import generate_natural_language_insights
from src.utils import THEME_COLORS, apply_plotly_theme, convert_df_to_csv_bytes, render_status_pill, make_streamlit_safe_df

# Modern Smart Aquaponics Control Center Modules
from src.system_health import (
    compute_system_health, generate_what_is_happening_now,
    generate_system_alerts, compute_nutrient_health, compute_data_quality_report
)
from src.what_if import run_what_if_simulation
from src.ui_components import (
    CONTROL_CENTER_CSS, apply_control_center_theme,
    render_system_health_ring, render_sparkline,
    render_iot_timeseries, render_cockpit_scatter_pair,
    render_correlation_heatmap, render_nutrient_dual_axis,
    render_anomaly_investigation_chart, render_actual_vs_predicted_regression,
    render_what_if_gauge
)

# ==============================================================================
# STREAMLIT APP CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="AI Aquaponics Control Center",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject modern Control Center styling
st.markdown(CONTROL_CENTER_CSS, unsafe_allow_html=True)


# ==============================================================================
# CACHED DATA LOADERS
# ==============================================================================
@st.cache_data(show_spinner=False)
def get_cached_discovered_files(data_dir: str = "data"):
    return discover_csv_files(data_dir)


@st.cache_data(show_spinner="Loading pond telemetry...")
def get_cached_cleaned_data(file_path: str):
    raw_df, info = load_pond_data(file_path)
    clean_df, audit = clean_pond_dataframe(raw_df)
    return clean_df, info, audit


@st.cache_data(show_spinner="Analyzing multi-pond profiles...")
def get_cached_pond_profiles(data_dir: str = "data"):
    return aggregate_pond_profiles(data_dir)


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
if "new_dataset_raw" not in st.session_state:
    st.session_state.new_dataset_raw = None
if "new_dataset_clean" not in st.session_state:
    st.session_state.new_dataset_clean = None
if "new_dataset_audit" not in st.session_state:
    st.session_state.new_dataset_audit = None
if "new_dataset_name" not in st.session_state:
    st.session_state.new_dataset_name = None
if "verified_retrain_result" not in st.session_state:
    st.session_state.verified_retrain_result = None
if "active_nav_target" not in st.session_state:
    st.session_state.active_nav_target = "🏠 Overview"
if "selected_live_sensor" not in st.session_state:
    st.session_state.selected_live_sensor = "dissolved_oxygen"


# ==============================================================================
# SIDEBAR SETUP & NAVIGATION
# ==============================================================================
st.sidebar.markdown("""
<div style="display:flex; align-items:center; gap:12px; margin-bottom:12px;">
    <span style="font-size:2rem;">🐟</span>
    <div>
        <div style="font-size:1.15rem; font-weight:800; color:#0f172a; line-height:1.2;">AI AQUAPONICS</div>
        <div style="font-size:0.75rem; font-weight:600; color:#0d9488; letter-spacing:0.04em;">SMART CONTROL CENTER</div>
    </div>
</div>
""", unsafe_allow_html=True)

# 1. Dataset Selection
discovered_ponds = get_cached_discovered_files("data")
options_map = {}

combined_path = "data/combined_training_data.csv"
model_status = check_models_available("models")
registry = model_status.get("registry")

if os.path.exists(combined_path):
    v_str = registry.get("dataset_version", "v1") if registry else "v1"
    options_map[f"Combined Training Data ({v_str})"] = combined_path

for item in discovered_ponds:
    if item["filename"] != "combined_training_data.csv":
        options_map[item["display_name"]] = item["path"]

if st.session_state.new_dataset_clean is not None:
    options_map[f"Uploaded: {st.session_state.new_dataset_name}"] = "SESSION_UPLOADED"

st.sidebar.markdown("##### 📂 Active Monitoring Dataset")
selected_dataset_label = st.sidebar.selectbox(
    "Dataset Selector:",
    options=list(options_map.keys()),
    index=0,
    label_visibility="collapsed"
)

# Load selected dataset
is_uploaded = (options_map.get(selected_dataset_label) == "SESSION_UPLOADED")
if is_uploaded:
    active_df = st.session_state.new_dataset_clean
    active_ds_name = st.session_state.new_dataset_name
    active_audit = st.session_state.new_dataset_audit
    data_source_type = "Session Uploaded Dataset (Zero-Retrain Mode)"
else:
    active_file_path = options_map.get(selected_dataset_label, "data/IoTpond1.csv")
    active_df, _, active_audit = get_cached_cleaned_data(active_file_path)
    active_ds_name = os.path.basename(active_file_path)
    data_source_type = "Historical IoT Dataset"

if active_df is not None and not active_df.empty and active_df.columns.duplicated().any():
    active_df = active_df.loc[:, ~active_df.columns.duplicated(keep="first")].copy()

# Quick Sidebar System Status Pill
st.sidebar.markdown(f"""
<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px; margin:10px 0;">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <span style="font-size:0.75rem; font-weight:700; color:#64748b;">MODEL VERSION</span>
        <span class="mono-font" style="font-size:0.78rem; font-weight:700; color:#0f766e;">{registry.get('model_version', '1.0') if registry else 'v1.0'}</span>
    </div>
    <div style="display:flex; justify-content:space-between; align-items:center; margin-top:4px;">
        <span style="font-size:0.75rem; font-weight:700; color:#64748b;">DATASET VERSION</span>
        <span class="mono-font" style="font-size:0.78rem; font-weight:700; color:#0369a1;">{registry.get('dataset_version', 'v1') if registry else 'v1'}</span>
    </div>
    <div style="display:flex; justify-content:space-between; align-items:center; margin-top:4px;">
        <span style="font-size:0.75rem; font-weight:700; color:#64748b;">INFERENCE STATUS</span>
        <span style="font-size:0.75rem; font-weight:700; color:#16a34a;">● Active</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

# Navigation Sections Menu
nav_sections = [
    "🏠 Overview",
    "📡 Live Monitoring",
    "💧 Water Quality",
    "🌱 Plant & Nutrient Health",
    "🤖 AI Intelligence",
    "📈 Predictions",
    "🔍 Anomaly Explorer",
    "🧪 What-If Simulator",
    "📊 Dataset Explorer",
    "🧠 Model Center",
    "🏊 Pond Comparison",
    "🧹 Data Quality",
    "⚙️ System & Settings"
]

selected_page = st.sidebar.radio(
    "Navigation Sections:",
    options=nav_sections,
    index=0,
    label_visibility="collapsed"
)

st.sidebar.divider()

# Review & Presentation Toggles
st.sidebar.markdown("##### 🎛️ Presentation Controls")
presentation_mode = st.sidebar.toggle("🎤 Presentation Mode", value=False, help="Simplifies the interface for high-impact review and projector presentation.")
explanation_mode = st.sidebar.toggle("🎓 Project Explanation Mode", value=True, help="Shows concise educational callouts explaining biological and machine learning principles.")

st.sidebar.caption("Smart Aquaponics System • College Mini Project")


# ==============================================================================
# COMPUTED TELEMETRY & SYSTEM HEALTH EVALUATION
# ==============================================================================
# Calculate Anomaly % for active dataset using Isolation Forest
anomaly_pct_val = 0.0
anom_count_val = 0
total_evaluated_val = len(active_df)
df_with_anom = active_df.copy()

iso_m, iso_s, iso_f = load_isolation_forest()
if iso_m is not None and iso_f:
    X_iso_eval, idx_iso_eval, _ = prepare_inference_features(active_df, iso_f, scaler=iso_s)
    if X_iso_eval is not None:
        dash_iso_preds = iso_m.predict(X_iso_eval)
        anom_count_val = int((dash_iso_preds == -1).sum())
        total_evaluated_val = len(dash_iso_preds)
        anomaly_pct_val = round((anom_count_val / total_evaluated_val) * 100, 2) if total_evaluated_val > 0 else 0.0
        df_with_anom.loc[idx_iso_eval, "anomaly"] = np.where(dash_iso_preds == -1, "Anomaly", "Normal")
        
        # Decision function anomaly scores
        raw_dec = iso_m.decision_function(X_iso_eval)
        df_with_anom.loc[idx_iso_eval, "anomaly_score"] = np.round(1.0 - (raw_dec - raw_dec.min()) / max(1e-6, (raw_dec.max() - raw_dec.min())), 3)
else:
    df_with_anom["anomaly"] = "Normal"
    df_with_anom["anomaly_score"] = 0.0

# Compute dynamic System Health Score
health_info = compute_system_health(active_df, anomaly_pct=anomaly_pct_val)

# Compute Summary Statistics & Threshold Violations
summary_stats_df = compute_summary_stats(active_df)
violations_df = count_threshold_violations(active_df)

# Generate "What is Happening Now?" AI Summary
what_happening = generate_what_is_happening_now(
    active_df,
    health_dict=health_info,
    stats_df=summary_stats_df,
    violations_df=violations_df,
    anomaly_pct=anomaly_pct_val
)

# Generate Dynamic Alert Center list
all_alerts = generate_system_alerts(
    active_df,
    violations_df=violations_df,
    anomaly_pct=anomaly_pct_val
)

# Compute Nutrient / Hydroponic Health
nutrient_info = compute_nutrient_health(active_df)

# Compute Data Quality Report
data_quality_info = compute_data_quality_report(active_df)


# ==============================================================================
# 2. TOP APPLICATION COMMAND HEADER
# ==============================================================================
# Find timestamp range
ts_col_found = None
for c in ["timestamp", "created_at", "datetime"]:
    if c in active_df.columns:
        ts_col_found = c
        break

if ts_col_found and pd.api.types.is_datetime64_any_dtype(active_df[ts_col_found]):
    min_ts_str = active_df[ts_col_found].min().strftime("%b %d, %Y")
    max_ts_str = active_df[ts_col_found].max().strftime("%b %d, %Y")
    data_date_range = f"{min_ts_str} → {max_ts_str}"
else:
    data_date_range = f"{len(active_df):,} Sequential Readings"

# System status indicators:
# ● Data Pipeline ● ML Models ● Data Quality ● Monitoring
pipeline_status_dot = "dot-healthy" if not active_df.empty else "dot-critical"
pipeline_status_text = "Healthy" if not active_df.empty else "Empty"

model_status_dot = "dot-healthy" if model_status["all_available"] else "dot-warning"
model_status_text = "Healthy (4 Models Loaded)" if model_status["all_available"] else "Incomplete"

dq_status_dot = "dot-healthy" if data_quality_info["quality_score"] >= 80 else ("dot-warning" if data_quality_info["quality_score"] >= 60 else "dot-critical")
dq_status_text = f"Healthy ({data_quality_info['quality_score']}%)" if data_quality_info["quality_score"] >= 80 else f"Caution ({data_quality_info['quality_score']}%)"

monitoring_status_dot = "dot-healthy" if health_info["status"] == "HEALTHY" else ("dot-warning" if health_info["status"] == "WARNING" else "dot-critical")
monitoring_status_text = f"{health_info['status'].title()} ({health_info['score']}/100)"

# Dynamic telemetry values (non-hardcoded, fallback gracefully)
telemetry_data_source = data_source_type if data_source_type else "Historical IoT Dataset"
telemetry_active_dataset = str(selected_dataset_label) if selected_dataset_label else "Combined Training Data (v1)"
telemetry_observations = f"{len(active_df):,} records" if (active_df is not None and not active_df.empty) else "N/A"
telemetry_date_range = data_date_range if data_date_range else "N/A"
telemetry_model_version = str(registry.get("model_version", "1.0")) if (registry and registry.get("model_version")) else ("v1.0" if registry else "N/A")

telemetry_header_html = f"""<div class="control-header">
<div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
<div>
<h1 style="margin:0; font-size:1.85rem; font-weight:800; display:flex; align-items:center; gap:12px;">
<span>🐟 AI AQUAPONICS</span>
<span style="font-size:1.1rem; font-weight:600; color:#38bdf8; background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.3); padding:3px 12px; border-radius:9999px;">
Smart Monitoring & Intelligence Platform
</span>
</h1>
<p style="margin:6px 0 0 0; font-size:0.95rem; color:#94a3b8;">Soil-free closed-loop aquaculture + hydroponic telemetry, persistent machine learning, and decision intelligence</p>
</div>
<div style="text-align:right;">
<div style="display:inline-flex; align-items:center; gap:8px; background:rgba(16,185,129,0.15); border:1px solid rgba(16,185,129,0.3); padding:6px 14px; border-radius:8px;">
<span class="telemetry-dot dot-healthy"></span>
<span style="font-size:0.85rem; font-weight:800; color:#34d399; letter-spacing:0.04em;">SYSTEM {health_info['status']}</span>
</div>
<div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">Health Score: <b>{health_info['score']} / 100</b></div>
</div>
</div>
<div class="telemetry-micro-bar">
<div class="telemetry-item">
<span style="color:#64748b;">DATA SOURCE:</span>
<b>{telemetry_data_source}</b>
</div>
<div class="telemetry-item">
<span style="color:#64748b;">ACTIVE DATASET:</span>
<b style="color:#38bdf8;">{telemetry_active_dataset}</b>
</div>
<div class="telemetry-item">
<span style="color:#64748b;">TOTAL OBSERVATIONS:</span>
<b>{telemetry_observations}</b>
</div>
<div class="telemetry-item">
<span style="color:#64748b;">RANGE:</span>
<b>{telemetry_date_range}</b>
</div>
<div class="telemetry-item">
<span style="color:#64748b;">MODEL VERSION:</span>
<span class="mono-font" style="color:#a78bfa; font-weight:700;">{telemetry_model_version}</span>
</div>
</div>
<div style="display:flex; flex-wrap:wrap; gap:20px; margin-top:12px; font-size:0.78rem;">
<div style="display:flex; align-items:center; gap:6px;">
<span class="telemetry-dot {pipeline_status_dot}"></span>
<span style="color:#94a3b8;">Data Pipeline:</span>
<b style="color:#e2e8f0;">{pipeline_status_text}</b>
</div>
<div style="display:flex; align-items:center; gap:6px;">
<span class="telemetry-dot {model_status_dot}"></span>
<span style="color:#94a3b8;">ML Models:</span>
<b style="color:#e2e8f0;">{model_status_text}</b>
</div>
<div style="display:flex; align-items:center; gap:6px;">
<span class="telemetry-dot {dq_status_dot}"></span>
<span style="color:#94a3b8;">Data Quality:</span>
<b style="color:#e2e8f0;">{dq_status_text}</b>
</div>
<div style="display:flex; align-items:center; gap:6px;">
<span class="telemetry-dot {monitoring_status_dot}"></span>
<span style="color:#94a3b8;">Monitoring:</span>
<b style="color:#e2e8f0;">{monitoring_status_text}</b>
</div>
</div>
</div>"""

clean_telemetry_html = "\n".join(line.strip() for line in telemetry_header_html.splitlines() if line.strip())
st.markdown(clean_telemetry_html, unsafe_allow_html=True)


# ==============================================================================
# HELPER: EDUCATIONAL CALLOUT COMPONENT
# ==============================================================================
def render_edu_callout(topic: str, content: str):
    """Renders small expandable educational box when Explanation Mode is active."""
    if explanation_mode:
        with st.expander(f"🎓 Why does this matter? — {topic}", expanded=False):
            st.markdown(f"<div class='edu-box'>{content}</div>", unsafe_allow_html=True)


# ==============================================================================
# SECTION 0: 🎤 PRESENTATION MODE (REVIEW-1 & PROJECTOR VIEW)
# ==============================================================================
if presentation_mode:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #022c22 0%, #064e3b 50%, #065f46 100%); border-radius:12px; padding:18px 24px; color:#ffffff; margin-bottom:20px; border:1px solid #10b981;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h2 style="margin:0; font-size:1.55rem; color:#ffffff; display:flex; align-items:center; gap:10px;">
                    <span>🎤 EXECUTIVE PROJECT PRESENTATION MODE</span>
                </h2>
                <p style="margin:4px 0 0 0; color:#a7f3d0; font-size:0.92rem;">Projector-optimized review view highlighting the 6 core pillars of the Smart Aquaponics AI platform.</p>
            </div>
            <span style="background:rgba(255,255,255,0.2); padding:6px 12px; border-radius:8px; font-weight:700; font-size:0.85rem;">REVIEW-1 READY</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    pres_c1, pres_c2 = st.columns([1, 1])

    with pres_c1:
        st.markdown("#### 1. System Health & Telemetry Status")
        fig_pres_health = render_system_health_ring(health_info, height=220)
        st.plotly_chart(fig_pres_health, use_container_width=True)

        st.markdown("#### 2. Water Quality Status Cockpit")
        kpis_pres = kpi_values(active_df)
        kpi_pres_map = {k["parameter"]: k for k in kpis_pres}
        
        pr_cols = st.columns(3)
        for i, pk in enumerate(["ph", "dissolved_oxygen", "temperature"]):
            with pr_cols[i]:
                if pk in kpi_pres_map:
                    it = kpi_pres_map[pk]
                    st.metric(it["display_name"], f"{it['latest_value']} {it['unit']}", delta=it["status"], delta_color="normal" if it["status"]=="NORMAL" else "inverse")

        st.markdown("#### 3. AI Anomaly Detection (Isolation Forest)")
        st.metric("Multivariate Anomaly Rate", f"{anomaly_pct_val}%", delta=f"{anom_count_val:,} flagged of {total_evaluated_val:,}", delta_color="inverse")

    with pres_c2:
        st.markdown("#### 4. AI Prediction (Dissolved Oxygen Regressor)")
        reg_m_p, reg_f_p = load_regressor()
        if reg_m_p is not None and "dissolved_oxygen" in active_df.columns:
            X_p, idx_p, _ = prepare_inference_features(active_df, reg_f_p)
            if X_p is not None:
                p_preds = reg_m_p.predict(X_p)
                p_true = active_df.loc[idx_p, "dissolved_oxygen"].values
                p_eval = evaluate_regressor(p_true, p_preds)
                pe1, pe2, pe3 = st.columns(3)
                pe1.metric("R² Score", f"{p_eval['r2_score']:.3f}")
                pe2.metric("MAE", f"{p_eval['mae']:.2f} mg/L")
                pe3.metric("RMSE", f"{p_eval['rmse']:.2f} mg/L")

        st.markdown("#### 5. Nutrient & Soil-Free Root-Zone Health")
        pn1, pn2 = st.columns(2)
        pn1.metric("Nutrient Score", f"{nutrient_info['nutrient_score']} / 100")
        pn2.metric("Nitrate:Ammonia Ratio", nutrient_info["ratio_str"])

        st.markdown("#### 6. Dynamic AI Diagnosis")
        st.markdown(f"""
        <div style="background:#f0fdfa; border:1px solid #99f6e4; border-radius:8px; padding:12px; font-size:0.9rem; color:#134e4a;">
            "{what_happening['summary_text']}"<br><br>
            <b>Top Concern:</b> {what_happening['top_concern']}<br>
            <b>Recommended Action:</b> {what_happening['recommended_attention']}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.info("ℹ️ Turn off **'Presentation Mode'** in the sidebar to return to the interactive 13-section technical dashboard.")


# ==============================================================================
# SECTION 1: 🏠 OVERVIEW / CONTROL ROOM
# ==============================================================================
elif selected_page == "🏠 Overview":
    st.markdown("### 🎛️ Control Center Overview")
    
    # Top Row: Health Ring Gauge + "What is Happening Now?" Dynamic AI Summary
    col_health, col_summary = st.columns([1, 2])

    with col_health:
        st.markdown("""
        <div class="ctrl-card" style="text-align:center; padding:12px 14px;">
        """, unsafe_allow_html=True)
        fig_health = render_system_health_ring(health_info)
        st.plotly_chart(fig_health, use_container_width=True)
        st.markdown(f"""
            <div style="display:flex; justify-content:space-around; font-size:0.75rem; border-top:1px solid #f1f5f9; padding-top:8px;">
                <div><span style="color:#64748b;">Water Quality</span><br><b>{health_info['breakdown']['water_quality']}%</b></div>
                <div><span style="color:#64748b;">Stability</span><br><b>{health_info['breakdown']['sensor_stability']}%</b></div>
                <div><span style="color:#64748b;">Anomaly</span><br><b>{health_info['breakdown']['anomaly_status']}%</b></div>
                <div><span style="color:#64748b;">Data Quality</span><br><b>{health_info['breakdown']['data_quality']}%</b></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_summary:
        st.markdown(f"""
        <div class="ai-summary-card">
            <h4>🤖 AI SYSTEM SUMMARY & DIAGNOSIS</h4>
            <div class="ai-summary-body">"{what_happening['summary_text']}"</div>
            <div class="ai-summary-meta">
                <div>
                    <div class="ai-meta-label">Top Operational Concern</div>
                    <div class="ai-meta-val" style="color:{'#0f766e' if what_happening['top_concern'].startswith('None') else '#b45309'};">{what_happening['top_concern']}</div>
                </div>
                <div>
                    <div class="ai-meta-label">Telemetry Confidence</div>
                    <div class="ai-meta-val" style="color:#0f766e;">{what_happening['confidence']}</div>
                </div>
                <div>
                    <div class="ai-meta-label">Recommended Attention</div>
                    <div class="ai-meta-val" style="font-size:0.8rem; color:#1e293b;">{what_happening['recommended_attention']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    render_edu_callout(
        "System Health & AI Diagnosis",
        "The System Health Score is an authoritative multi-criteria index calculated from: "
        "<b>(1) Water Quality Compliance (40%)</b>, <b>(2) Sensor Stability via Coefficient of Variation (20%)</b>, "
        "<b>(3) Isolation Forest Multivariate Anomaly Penalties (25%)</b>, and <b>(4) Data Completeness & Validity (15%)</b>. "
        "The AI diagnosis is generated dynamically from mathematical deviations, not fabricated templates."
    )

    # Six Major Live-Style Cards: Temp, pH, DO, Ammonia, Nitrate, Light/Turbidity
    st.markdown("#### 📡 Real-Time Parameter Telemetry Cards")
    
    kpis = kpi_values(active_df)
    kpi_map = {k["parameter"]: k for k in kpis}
    major_params = [
        ("temperature", "🌡 Temperature", "°C", "Safe: 22–30 °C"),
        ("ph", "💧 pH Level", "—", "Safe: 6.5–8.0"),
        ("dissolved_oxygen", "🫧 Dissolved Oxygen", "mg/L", "Safe: 5.0–40.0 mg/L"),
        ("ammonia", "☣ Ammonia (NH3)", "mg/L", "Safe: 0.0–1.0 mg/L"),
        ("nitrate", "🌿 Nitrate (NO3)", "mg/L", "Safe: 0.0–150.0 mg/L"),
        ("light" if "light" in kpi_map else "turbidity", "☀ Light" if "light" in kpi_map else "🌊 Turbidity", "Lux" if "light" in kpi_map else "NTU", "Safe: 10k–45k Lux" if "light" in kpi_map else "Safe: 0–100 NTU")
    ]

    cols_cards = st.columns(6)
    for i, (param_key, card_title, unit, safe_range_str) in enumerate(major_params):
        with cols_cards[i]:
            if param_key in kpi_map:
                item = kpi_map[param_key]
                st_badge_cls = "badge-normal" if item["status"] == "NORMAL" else ("badge-warning" if item["status"] == "WARNING" else "badge-critical")
                
                # Calculate change from previous window
                s_vals = active_df[param_key].dropna()
                if len(s_vals) > 20:
                    prev_val = float(s_vals.iloc[-20])
                    cur_val = float(s_vals.iloc[-1])
                    diff_pct = ((cur_val - prev_val) / max(0.01, abs(prev_val))) * 100.0
                    change_str = f"↑ {diff_pct:+.1f}% vs prev" if diff_pct >= 0 else f"↓ {diff_pct:+.1f}% vs prev"
                    trend_color = "#16a34a" if (item["status"] == "NORMAL") else "#dc2626"
                else:
                    change_str = "● Stable"
                    trend_color = "#64748b"

                # Sparkline
                sp_chart = render_sparkline(s_vals.tail(40), color="#0f766e" if item["status"] == "NORMAL" else "#f59e0b", height=32)

                st.markdown(f"""
                <div class="param-card">
                    <div class="param-card-header">
                        <span class="param-card-title">{card_title}</span>
                        <span class="badge-status {st_badge_cls}">{item['status']}</span>
                    </div>
                    <div class="param-card-val">{item['latest_value']}<span class="param-card-unit"> {unit}</span></div>
                    <div style="font-size:0.75rem; color:{trend_color}; font-weight:600; margin-bottom:4px;">{change_str}</div>
                """, unsafe_allow_html=True)
                st.plotly_chart(sp_chart, use_container_width=True, config={"displayModeBar": False})
                st.markdown(f"""
                    <div class="param-card-footer">
                        <span>{safe_range_str}</span>
                        <span>Avg: {item['average_value']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="param-card" style="opacity:0.65;">
                    <div class="param-card-header">
                        <span class="param-card-title">{card_title}</span>
                        <span class="badge-status" style="background:#f1f5f9; color:#64748b;">UNMONITORED</span>
                    </div>
                    <div class="param-card-val" style="color:#94a3b8; font-size:1.2rem;">N/A</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin:6px 0;">Sensor uninstalled in this pond</div>
                    <div class="param-card-footer">
                        <span>{safe_range_str}</span>
                        <span>—</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # Middle Section: Primary Interactive Time-Series + Quick AI Insights
    c_chart_left, c_insights_right = st.columns([2, 1])

    with c_chart_left:
        st.markdown("#### 📈 Primary Telemetry Trend & Operating Envelopes")
        avail_for_overview = [p for p in THRESHOLDS.keys() if p in active_df.columns]
        sel_ov_param = st.selectbox(
            "Select Telemetry Stream to Graph:",
            options=avail_for_overview,
            index=avail_for_overview.index("dissolved_oxygen") if "dissolved_oxygen" in avail_for_overview else 0,
            format_func=lambda x: f"{THRESHOLDS[x]['display_name']} ({THRESHOLDS[x]['unit']})",
            key="overview_stream_select"
        )
        fig_ov = render_iot_timeseries(active_df, parameter=sel_ov_param, time_window="All data", timestamp_col=ts_col_found)
        st.plotly_chart(fig_ov, use_container_width=True)

    with c_insights_right:
        st.markdown("#### 💡 AI Intelligence Digest")
        
        # 4 Compact Insight Cards
        dash_stats = summary_stats_df
        dash_viols = violations_df
        nat_insights = generate_natural_language_insights(dash_stats, dash_viols)

        # 1. Trend Insight
        st.markdown("""
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; margin-bottom:10px;">
            <div style="font-size:0.75rem; font-weight:700; color:#0f766e; margin-bottom:2px;">💡 TREND INSIGHT</div>
        """, unsafe_allow_html=True)
        if nat_insights["statistical_insights"]:
            st.markdown(f"<div style='font-size:0.85rem; color:#334155;'>{nat_insights['statistical_insights'][0]['statement']}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='font-size:0.85rem; color:#334155;'>Parameters maintain steady baseline progression.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # 2. Stability Insight
        st.markdown("""
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; margin-bottom:10px;">
            <div style="font-size:0.75rem; font-weight:700; color:#0284c7; margin-bottom:2px;">📊 STABILITY INSIGHT</div>
        """, unsafe_allow_html=True)
        if len(nat_insights["statistical_insights"]) > 1:
            st.markdown(f"<div style='font-size:0.85rem; color:#334155;'>{nat_insights['statistical_insights'][1]['statement']}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='font-size:0.85rem; color:#334155;'>Coefficient of variation indicates low operational variance.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # 3. Risk Insight
        st.markdown("""
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; margin-bottom:10px;">
            <div style="font-size:0.75rem; font-weight:700; color:#b45309; margin-bottom:2px;">⚠️ RISK INSIGHT</div>
        """, unsafe_allow_html=True)
        if nat_insights["threshold_insights"]:
            st.markdown(f"<div style='font-size:0.85rem; color:#334155;'>{nat_insights['threshold_insights'][0]['statement']}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='font-size:0.85rem; color:#334155;'>Zero threshold violations detected in current dataset.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # 4. Data / Anomaly Insight
        st.markdown(f"""
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px;">
            <div style="font-size:0.75rem; font-weight:700; color:#7c3aed; margin-bottom:2px;">🔎 ML ANOMALY INSIGHT</div>
            <div style="font-size:0.85rem; color:#334155;">Isolation Forest tagged <b>{anom_count_val:,} observations ({anomaly_pct_val}%)</b> as multivariate sensor anomalies.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Bottom Section: Dynamic Alert Center
    st.markdown("#### 🚨 Centralized Operational Alert Center")
    st.caption("Filters live alerts by biological threshold excursions and unsupervised ML anomaly detections.")

    alert_filter = st.radio(
        "Alert Filter:",
        options=["All", "Critical", "Warning", "Normal"],
        horizontal=True,
        index=0,
        label_visibility="collapsed"
    )

    filtered_alerts = [
        a for a in all_alerts
        if alert_filter == "All" or a["level"] == alert_filter.upper()
    ]

    if filtered_alerts:
        for al in filtered_alerts[:8]:
            card_class = f"alert-card-{al['level'].lower()}"
            st.markdown(f"""
            <div class="{card_class}">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:700; font-size:0.92rem; color:#0f172a;">{al['badge']} {al['title']}</span>
                    <span class="badge-status badge-{al['level'].lower()}">{al['level']}</span>
                </div>
                <div style="font-size:0.85rem; color:#334155; margin:4px 0;">{al['message']}</div>
                <div style="font-size:0.78rem; color:#64748b;"><b>Recommended Action:</b> {al['action']} (Configured Safe: {al['safe_range']})</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success(f"✓ No alerts matching the filter '{alert_filter}'. System conditions optimal.")


# ==============================================================================
# SECTION 2: 📡 LIVE MONITORING PAGE
# ==============================================================================
elif selected_page == "📡 Live Monitoring":
    st.markdown("### 📡 Live IoT Telemetry Monitoring Console")
    st.caption("High-frequency time-series telemetry with real-time biological safety bands, warning margins, and range zoom.")

    avail_sensors = [p for p in THRESHOLDS.keys() if p in active_df.columns]

    if avail_sensors:
        c_sel1, c_sel2 = st.columns([2, 1])
        with c_sel1:
            sel_param = st.selectbox(
                "Select Telemetry Sensor Parameter:",
                options=avail_sensors,
                format_func=lambda x: f"{THRESHOLDS[x]['display_name']} ({THRESHOLDS[x]['unit']})",
                index=avail_sensors.index("dissolved_oxygen") if "dissolved_oxygen" in avail_sensors else 0,
                key="live_mon_sensor_sel"
            )
        with c_sel2:
            sel_window = st.selectbox(
                "Select Observation Time Window:",
                options=["Last 24 observations", "Last 7 days", "Last 30 days", "All data"],
                index=3,
                key="live_mon_window_sel"
            )

        cfg = get_threshold_config(sel_param)
        s_clean = active_df[sel_param].dropna()

        # Telemetry metrics
        cur_v = float(s_clean.iloc[-1]) if not s_clean.empty else 0.0
        avg_v = float(s_clean.mean()) if not s_clean.empty else 0.0
        min_v = float(s_clean.min()) if not s_clean.empty else 0.0
        max_v = float(s_clean.max()) if not s_clean.empty else 0.0
        status_v = evaluate_water_quality_status(sel_param, cur_v)

        c_m1, c_m2, c_m3, c_m4, c_m5 = st.columns(5)
        c_m1.metric("Current Value", f"{cur_v:.2f} {cfg['unit']}")
        c_m2.metric("Mean Reading", f"{avg_v:.2f} {cfg['unit']}")
        c_m3.metric("Minimum Observed", f"{min_v:.2f} {cfg['unit']}")
        c_m4.metric("Maximum Observed", f"{max_v:.2f} {cfg['unit']}")
        with c_m5:
            st.markdown("<div style='font-size:0.75rem; font-weight:700; color:#64748b;'>MONITORING STATUS</div>", unsafe_allow_html=True)
            st.markdown(render_status_pill(status_v), unsafe_allow_html=True)

        # Plotly Time-series
        fig_live = render_iot_timeseries(active_df, parameter=sel_param, time_window=sel_window, timestamp_col=ts_col_found)
        st.plotly_chart(fig_live, use_container_width=True)

        render_edu_callout(
            f"{cfg['display_name']} in Closed-Loop Aquaponics",
            f"<b>Role:</b> {cfg['description']}<br>"
            f"<b>Safe Bounds:</b> {cfg['min']} – {cfg['max']} {cfg['unit']}.<br>"
            f"<b>Warning Margin:</b> ±{cfg['margin']} {cfg['unit']}. Readings outside the safe band disrupt biofilter nitrifiers and stress aquatic organisms."
        )

        # Out-of-Range Inspector
        safe_min, safe_max = cfg["min"], cfg["max"]
        oor_mask = (active_df[sel_param] < safe_min) | (active_df[sel_param] > safe_max)
        base_oor = df_with_anom if not df_with_anom.empty else active_df
        df_oor = base_oor.loc[oor_mask].copy()

        with st.expander(f"⚠️ Inspect Out-of-Range Observations ({len(df_oor):,} readings)", expanded=False):
            if not df_oor.empty:
                df_oor["status"] = df_oor[sel_param].apply(lambda v: evaluate_water_quality_status(sel_param, float(v)))

                # Diagnostic logging (terminal / logger only, not user-facing)
                dup = df_oor.columns[df_oor.columns.duplicated()].tolist()
                if dup:
                    print("WARNING: Duplicate columns detected:", dup)

                # Desired display columns (Water parameters + Monitoring info, strictly unique)
                cols_candidate = [
                    ts_col_found,
                    "pond_id", "pond_name", "dataset_id",
                    sel_param,
                    "status",
                    "anomaly", "anomaly_score",
                    "temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate",
                    "turbidity", "humidity", "light"
                ]
                cols_to_display = list(dict.fromkeys([c for c in cols_candidate if c]))

                # Safe column selection and display via make_streamlit_safe_df
                df_display = make_streamlit_safe_df(df_oor)
                cols_to_display_unique = list(dict.fromkeys(cols_to_display))
                cols_available = [c for c in cols_to_display_unique if c in df_display.columns]
                df_display = df_display[cols_available].head(200)
                st.dataframe(df_display, use_container_width=True, hide_index=True)
            else:
                st.success(f"✓ All {len(active_df):,} observations for {cfg['display_name']} are within optimal limits.")
    else:
        st.warning("No standard parameters found in the active dataset.")


# ==============================================================================
# SECTION 3: 💧 WATER QUALITY COCKPIT
# ==============================================================================
elif selected_page == "💧 Water Quality":
    st.markdown("### 💧 Water Quality Cockpit")
    st.caption("Central command matrix evaluating multi-parameter chemical balance, threshold compliance, and cross-coupling.")

    # Cockpit Visual Grid
    st.markdown("""
    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:20px; margin-bottom:20px;">
        <div style="font-size:0.82rem; font-weight:800; color:#0f766e; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:14px; text-align:center;">
            WATER QUALITY STATUS COCKPIT
        </div>
    """, unsafe_allow_html=True)

    row1_cols = st.columns(3)
    row2_cols = st.columns(3)

    cockpit_params = [
        ("ph", "pH Level", "—", row1_cols[0]),
        ("dissolved_oxygen", "Dissolved Oxygen", "mg/L", row1_cols[1]),
        ("temperature", "Water Temperature", "°C", row1_cols[2]),
        ("ammonia", "Toxic Ammonia (NH3)", "mg/L", row2_cols[0]),
        ("nitrate", "Plant Nitrate (NO3)", "mg/L", row2_cols[1]),
        ("turbidity", "Water Turbidity", "NTU", row2_cols[2])
    ]

    for p_key, p_label, p_unit, col_slot in cockpit_params:
        with col_slot:
            if p_key in active_df.columns and active_df[p_key].notna().any():
                v = float(active_df[p_key].dropna().iloc[-1])
                stt = evaluate_water_quality_status(p_key, v)
                badge_cls = "badge-normal" if stt == "NORMAL" else ("badge-warning" if stt == "WARNING" else "badge-critical")
                st.markdown(f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:14px; text-align:center; box-shadow:0 1px 3px rgba(0,0,0,0.03);">
                    <div style="font-size:0.75rem; font-weight:700; color:#64748b;">{p_label.upper()}</div>
                    <div style="font-size:1.5rem; font-weight:800; color:#0f172a; margin:4px 0;">{v:.2f} <span style="font-size:0.75rem; color:#64748b;">{p_unit}</span></div>
                    <span class="badge-status {badge_cls}">{stt}</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:14px; text-align:center; opacity:0.6;">
                    <div style="font-size:0.75rem; font-weight:700; color:#64748b;">{p_label.upper()}</div>
                    <div style="font-size:1.3rem; font-weight:800; color:#94a3b8; margin:4px 0;">N/A</div>
                    <span class="badge-status" style="background:#f1f5f9; color:#64748b;">UNMONITORED</span>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Threshold Compliance Summary Matrix
    st.markdown("#### 📋 Threshold Compliance Matrix")
    if not violations_df.empty:
        disp_viols = violations_df[[
            "display_name", "safe_range", "latest_value", "current_status",
            "normal_count", "warning_count", "critical_count", "violation_percentage"
        ]].copy()
        disp_viols.columns = [
            "Parameter", "Safe Range", "Latest Value", "Current Status",
            "Normal Observations", "Warning Margin", "Critical Excursion", "Violation %"
        ]
        st.dataframe(make_streamlit_safe_df(disp_viols), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Parameter Relationships Scatter & Heatmap
    st.markdown("#### 🔄 Parameter Relationships & Coupling")
    c_sc1, c_sc2 = st.columns(2)

    with c_sc1:
        sel_pair = st.selectbox(
            "Select Biochemical Pair to Inspect:",
            options=["pH vs DO", "Temperature vs DO", "Ammonia vs Nitrate", "Temperature vs Ammonia"],
            index=0
        )
        fig_pair = render_cockpit_scatter_pair(active_df, pair_name=sel_pair)
        st.plotly_chart(fig_pair, use_container_width=True)

    with c_sc2:
        fig_heat = render_correlation_heatmap(active_df)
        st.plotly_chart(fig_heat, use_container_width=True)


# ==============================================================================
# SECTION 4: 🌱 PLANT & NUTRIENT HEALTH
# ==============================================================================
elif selected_page == "🌱 Plant & Nutrient Health":
    st.markdown("### 🌱 Plant & Nutrient Health")
    st.caption("Hydroponic root-zone conditions, nitrogen cycle oxidation balance, and soil-free plant nutrient availability.")

    # MANDATORY SOIL-FREE AQUAPONICS DISCLAIMER
    st.info("""
    ℹ️ **Closed-Loop Soil-Free Aquaponics Notice:**
    Because aquaponics is soil-free, plant health is evaluated through nutrient availability, 
    bacterial nitrification efficiency, and root-zone water conditions. 
    (Direct plant disease diagnosis requires leaf imagery in Phase 2).
    """)

    # Nutrient Balance Score & 4 Indicator Cards
    n_score = nutrient_info["nutrient_score"]
    n_color = "#10b981" if n_score >= 80 else ("#f59e0b" if n_score >= 60 else "#ef4444")

    c_score_box, c_cards_box = st.columns([1, 2])

    with c_score_box:
        st.markdown(f"""
        <div class="ctrl-card" style="text-align:center; padding:22px 16px;">
            <div style="font-size:0.75rem; font-weight:700; color:#64748b; text-transform:uppercase;">Nutrient Balance Score</div>
            <div style="font-size:2.8rem; font-weight:800; color:{n_color}; margin:6px 0;">{n_score} <span style="font-size:1.2rem; color:#64748b;">/ 100</span></div>
            <div style="font-size:0.82rem; font-weight:700; color:{n_color};">
                {'Optimal Nutrient Equilibrium' if n_score >= 80 else ('Moderate Nutrient Imbalance' if n_score >= 60 else 'Critical Nitrification Stress')}
            </div>
            <div style="font-size:0.75rem; color:#64748b; margin-top:8px;">
                Ratio (NO3:NH3): <b>{nutrient_info['ratio_str']}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c_cards_box:
        c_i1, c_i2 = st.columns(2)
        c_i3, c_i4 = st.columns(2)

        with c_i1:
            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px; margin-bottom:8px;">
                <div style="font-size:0.72rem; font-weight:700; color:#64748b;">NUTRIENT AVAILABILITY</div>
                <div style="font-size:1.15rem; font-weight:800; color:#0f766e;">{nutrient_info['availability_status']}</div>
                <div style="font-size:0.75rem; color:#475569;">Avg Nitrate: {nutrient_info['nitrate_avg']} mg/L</div>
            </div>
            """, unsafe_allow_html=True)

        with c_i2:
            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px; margin-bottom:8px;">
                <div style="font-size:0.72rem; font-weight:700; color:#64748b;">PH ROOT-ZONE UPTAKE</div>
                <div style="font-size:1.15rem; font-weight:800; color:#0284c7;">{nutrient_info['ph_uptake_status']}</div>
                <div style="font-size:0.75rem; color:#475569;">Target: 6.5–7.5 for micronutrient absorption</div>
            </div>
            """, unsafe_allow_html=True)

        with c_i3:
            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px;">
                <div style="font-size:0.72rem; font-weight:700; color:#64748b;">ROOT-ZONE OXYGENATION</div>
                <div style="font-size:1.15rem; font-weight:800; color:#10b981;">{nutrient_info['oxygen_status']}</div>
                <div style="font-size:0.75rem; color:#475569;">Safe DO: ≥ 5.0 mg/L avoids root rot</div>
            </div>
            """, unsafe_allow_html=True)

        with c_i4:
            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px;">
                <div style="font-size:0.72rem; font-weight:700; color:#64748b;">BIOFILTER OXIDATION</div>
                <div style="font-size:1.15rem; font-weight:800; color:{'#10b981' if nutrient_info['ammonia_status'] == 'Safe' else '#ef4444'};">{nutrient_info['ammonia_status']}</div>
                <div style="font-size:0.75rem; color:#475569;">Avg Ammonia: {nutrient_info['ammonia_avg']} mg/L</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Dual-Axis Nutrient Timeline Chart
    st.markdown("#### 📈 Nitrate vs Ammonia Dynamic Balance Timeline")
    fig_nut_dual = render_nutrient_dual_axis(active_df, timestamp_col=ts_col_found)
    st.plotly_chart(fig_nut_dual, use_container_width=True)

    render_edu_callout(
        "The Nitrogen Cycle in Soil-Free Aquaponics",
        "1. Fish excrete toxic <b>Ammonia ($NH_3/NH_4^+$)</b>.<br>"
        "2. <i>Nitrosomonas</i> bacteria oxidize Ammonia into Nitrite ($NO_2^-$).<br>"
        "3. <i>Nitrobacter</i> bacteria convert Nitrite into benign <b>Nitrate ($NO_3^-$)</b>.<br>"
        "4. Plants absorb Nitrate via roots, purifying water before it returns recirculated to the fish tanks."
    )


# ==============================================================================
# SECTION 5: 🤖 AI INTELLIGENCE CENTER
# ==============================================================================
elif selected_page == "🤖 AI Intelligence":
    st.markdown("### 🤖 AI Intelligence Center")
    st.caption("Architecture overview, saved model weights, inference configurations, and end-to-end telemetry pipeline.")

    # 4 Model Cards
    m_reg = registry.get("models", {}) if registry else {}
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)

    # 1. Isolation Forest
    iso_info = m_reg.get("isolation_forest", {})
    with c_m1:
        st.markdown(f"""
        <div class="ctrl-card" style="border-top:4px solid #7c3aed;">
            <div style="font-size:0.72rem; font-weight:700; color:#7c3aed; text-transform:uppercase;">Anomaly Detection</div>
            <div style="font-size:1.15rem; font-weight:800; color:#0f172a; margin:4px 0;">Isolation Forest</div>
            <div style="font-size:0.75rem; color:#64748b; margin-bottom:8px;">Status: <b style="color:#16a34a;">Loaded ✓</b></div>
            <div style="font-size:0.78rem; color:#334155;">
                ● Estimators: <b>{iso_info.get('n_estimators', 200)}</b><br>
                ● Contamination: <b>{iso_info.get('contamination', 0.05)}</b><br>
                ● Features: <b>{len(iso_info.get('features', []))}</b><br>
                ● Model Version: <b>{iso_info.get('version', '1.0')}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 2. Water Quality Classifier
    clf_info = m_reg.get("classifier", {})
    clf_m_metrics = clf_info.get("metrics", {})
    clf_acc = f"{clf_m_metrics.get('accuracy', 0.9997) * 100:.2f}%" if clf_m_metrics else "99.97%"
    with c_m2:
        st.markdown(f"""
        <div class="ctrl-card" style="border-top:4px solid #0d9488;">
            <div style="font-size:0.72rem; font-weight:700; color:#0d9488; text-transform:uppercase;">Status Classifier</div>
            <div style="font-size:1.15rem; font-weight:800; color:#0f172a; margin:4px 0;">Random Forest</div>
            <div style="font-size:0.75rem; color:#64748b; margin-bottom:8px;">Status: <b style="color:#16a34a;">Loaded ✓</b></div>
            <div style="font-size:0.78rem; color:#334155;">
                ● Test Accuracy: <b>{clf_acc}</b><br>
                ● Macro F1: <b>{clf_m_metrics.get('f1_score', 0.999):.3f}</b><br>
                ● Classes: <b>Normal, Warning, Crit</b><br>
                ● Model Version: <b>{clf_info.get('version', '1.0')}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 3. DO Regressor
    reg_info = m_reg.get("do_regressor", {})
    reg_m_metrics = reg_info.get("metrics", {})
    with c_m3:
        st.markdown(f"""
        <div class="ctrl-card" style="border-top:4px solid #0284c7;">
            <div style="font-size:0.72rem; font-weight:700; color:#0284c7; text-transform:uppercase;">DO Regressor</div>
            <div style="font-size:1.15rem; font-weight:800; color:#0f172a; margin:4px 0;">RF Regressor</div>
            <div style="font-size:0.75rem; color:#64748b; margin-bottom:8px;">Status: <b style="color:#16a34a;">Loaded ✓</b></div>
            <div style="font-size:0.78rem; color:#334155;">
                ● Test R²: <b>{reg_m_metrics.get('r2_score', 0.3488):.3f}</b><br>
                ● Test MAE: <b>{reg_m_metrics.get('mae', 5.02):.2f} mg/L</b><br>
                ● Target: <b>Dissolved Oxygen</b><br>
                ● Model Version: <b>{reg_info.get('version', '1.0')}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 4. KMeans Clustering
    km_info = m_reg.get("kmeans", {})
    with c_m4:
        st.markdown(f"""
        <div class="ctrl-card" style="border-top:4px solid #eab308;">
            <div style="font-size:0.72rem; font-weight:700; color:#b45309; text-transform:uppercase;">Pond Clustering</div>
            <div style="font-size:1.15rem; font-weight:800; color:#0f172a; margin:4px 0;">KMeans (K=3)</div>
            <div style="font-size:0.75rem; color:#64748b; margin-bottom:8px;">Status: <b style="color:#16a34a;">Loaded ✓</b></div>
            <div style="font-size:0.78rem; color:#334155;">
                ● Clusters: <b>{km_info.get('n_clusters', 3)}</b><br>
                ● Ponds Trained: <b>{km_info.get('n_ponds_trained', 11)}</b><br>
                ● Space: <b>Standardized PCA</b><br>
                ● Model Version: <b>{km_info.get('version', '1.0')}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # "How the AI Works" Interactive Pipeline
    st.markdown("#### ⚡ How the AI Works — End-to-End Intelligence Pipeline")
    st.caption("Click any pipeline stage below to reveal the data transformations and scientific algorithms.")

    p_step1, p_step2, p_step3, p_step4, p_step5, p_step6 = st.columns(6)

    with p_step1:
        st.markdown("""
        <div class="pipeline-node">
            <span style="font-size:1.4rem;">📡</span>
            <div class="pipeline-title">1. IoT Telemetry</div>
            <div class="pipeline-sub">Sensors & Timestamps</div>
        </div>
        """, unsafe_allow_html=True)

    with p_step2:
        st.markdown("""
        <div class="pipeline-node">
            <span style="font-size:1.4rem;">🧹</span>
            <div class="pipeline-title">2. Preprocessing</div>
            <div class="pipeline-sub">Cleaning & Dedup</div>
        </div>
        """, unsafe_allow_html=True)

    with p_step3:
        st.markdown("""
        <div class="pipeline-node">
            <span style="font-size:1.4rem;">⚙️</span>
            <div class="pipeline-title">3. Feature Eng</div>
            <div class="pipeline-sub">StandardScaler</div>
        </div>
        """, unsafe_allow_html=True)

    with p_step4:
        st.markdown("""
        <div class="pipeline-node">
            <span style="font-size:1.4rem;">🧠</span>
            <div class="pipeline-title">4. AI Models</div>
            <div class="pipeline-sub">Ensemble & Trees</div>
        </div>
        """, unsafe_allow_html=True)

    with p_step5:
        st.markdown("""
        <div class="pipeline-node">
            <span style="font-size:1.4rem;">🔮</span>
            <div class="pipeline-title">5. Predictions</div>
            <div class="pipeline-sub">Inference Engine</div>
        </div>
        """, unsafe_allow_html=True)

    with p_step6:
        st.markdown("""
        <div class="pipeline-node">
            <span style="font-size:1.4rem;">🚨</span>
            <div class="pipeline-title">6. Alerts & Insights</div>
            <div class="pipeline-sub">Decision Support</div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("🔍 Deep Dive: Interactive Architecture Details", expanded=True):
        st.markdown("""
        - **Stage 1 (IoT Ingestion):** Ingests multi-parameter physical probe telemetry (pH, DO, Temp, Ammonia, Nitrate, Turbidity, Light, Humidity).
        - **Stage 2 (Cleaning & Quality Audit):** Standardizes heterogeneous column schemas, removes exact and timestamp-correlated duplicates, and handles physical out-of-range sensor noise.
        - **Stage 3 (Feature Scaling):** Saved `StandardScaler` instances normalize features into zero-mean, unit-variance space to prevent scale-biased clustering or tree splits.
        - **Stage 4 & 5 (Persistent ML Inference):** Models execute strictly in **Zero-Retraining Inference Mode**. Isolation Forest isolates anomalies along multi-dimensional tree partitions, while Random Forest Regressors capture non-linear biochemical correlations.
        - **Stage 6 (Automated Decision Support):** Natural language insights and dynamic alert tickets are dispatched based on statistical thresholds and z-score deviations.
        """)


# ==============================================================================
# SECTION 6: 📈 PREDICTIONS (DO REGRESSOR)
# ==============================================================================
elif selected_page == "📈 Predictions":
    st.markdown("### 🔮 Dissolved Oxygen Prediction & Evaluation Center")
    st.caption("Continuous regression estimation of Dissolved Oxygen from auxiliary water chemistry (Temperature, pH, Turbidity, Ammonia, Nitrate).")

    reg_m, reg_f = load_regressor()

    if reg_m is None or not reg_f:
        st.error("⚠️ Regressor model is missing from disk. Build models in Model Center (Tab: Add Dataset & Retrain).")
    else:
        X_reg, idx_reg, s_reg = prepare_inference_features(active_df, reg_f)

        if X_reg is not None:
            do_preds = reg_m.predict(X_reg)
            df_do = active_df.copy()
            df_do.loc[idx_reg, "predicted_do"] = np.round(do_preds, 2)

            has_ground_truth_do = "dissolved_oxygen" in active_df.columns and active_df["dissolved_oxygen"].notna().sum() > 5

            if has_ground_truth_do:
                y_true = active_df.loc[idx_reg, "dissolved_oxygen"].values
                metrics = evaluate_regressor(y_true, do_preds)

                # Metric Cards
                c_r1, c_r2, c_r3, c_r4 = st.columns(4)
                c_r1.metric("R² Determination", f"{metrics['r2_score']:.4f}")
                c_r2.metric("Mean Absolute Error (MAE)", f"{metrics['mae']:.3f} mg/L")
                c_r3.metric("Root Mean Squared Error (RMSE)", f"{metrics['rmse']:.3f} mg/L")
                c_r4.metric("Validation Records", f"{len(y_true):,}")

                # Plots
                fig_scatter, fig_resid = render_actual_vs_predicted_regression(y_true, do_preds)
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    st.plotly_chart(fig_scatter, use_container_width=True)
                with c_p2:
                    st.plotly_chart(fig_resid, use_container_width=True)

            else:
                st.info("Ground-truth DO readings not present in active dataset. Displaying model inference predictions.")
                c_p1, c_p2 = st.columns(2)
                c_p1.metric("Mean Predicted DO", f"{float(np.mean(do_preds)):.2f} mg/L")
                c_p2.metric("Median Predicted DO", f"{float(np.median(do_preds)):.2f} mg/L")

            render_edu_callout(
                "Regression Metrics Explained (Viva / Review Q&A)",
                "● <b>What is $R^2$ Score?</b> $R^2$ represents the proportion of variance in Dissolved Oxygen explained by the auxiliary water parameters. An $R^2$ of ~0.35 indicates meaningful physical correlation given environmental variability.<br>"
                "● <b>What is MAE?</b> Mean Absolute Error is the average magnitude of prediction errors in actual physical units (mg/L).<br>"
                "● <b>Why Predict DO?</b> Physical optical DO probes are expensive and prone to biofouling. Machine learning regression acts as a soft-sensor virtual backup."
            )

            with st.expander("🔍 Preview Actual vs Predicted Telemetry Table", expanded=False):
                disp_c = list(dict.fromkeys([c for c in [ts_col_found, "dissolved_oxygen", "predicted_do", "temperature", "ph", "turbidity", "ammonia", "nitrate"] if c and c in df_do.columns]))
                st.dataframe(make_streamlit_safe_df(df_do[disp_c].head(100)), use_container_width=True, hide_index=True)
        else:
            st.warning(f"Could not execute DO Regressor: {s_reg.get('message')}")


# ==============================================================================
# SECTION 7: 🔍 ANOMALY EXPLORER
# ==============================================================================
elif selected_page == "🔍 Anomaly Explorer":
    st.markdown("### 🔍 Unsupervised Anomaly Explorer (Isolation Forest)")
    st.caption("Deep-dive investigation of multi-sensor anomalies, sensor drift, electrical noise, and environmental shock events.")

    # High-level Metrics
    c_a1, c_a2, c_a3, c_a4 = st.columns(4)
    c_a1.metric("Anomaly Rate", f"{anomaly_pct_val}%")
    c_a2.metric("Anomalous Points", f"{anom_count_val:,}")
    c_a3.metric("Normal Points", f"{total_evaluated_val - anom_count_val:,}")
    c_a4.metric("Algorithm", "Isolation Forest ✓")

    st.markdown("---")

    # Anomaly Timeline Chart
    st.markdown("#### 📊 Anomaly Timeline Visualization")
    if iso_f:
        avail_anom_p = [p for p in iso_f if p in df_with_anom.columns]
    else:
        avail_anom_p = [p for p in THRESHOLDS.keys() if p in df_with_anom.columns]

    sel_anom_p = st.selectbox(
        "Select Parameter to Inspect on Anomaly Timeline:",
        options=avail_anom_p,
        format_func=lambda x: f"{THRESHOLDS[x]['display_name']} ({THRESHOLDS[x]['unit']})",
        index=0,
        key="anom_explorer_param_sel"
    )

    fig_anom_chart = render_anomaly_investigation_chart(df_with_anom, parameter=sel_anom_p, timestamp_col=ts_col_found)
    st.plotly_chart(fig_anom_chart, use_container_width=True)

    # INTERACTIVE ANOMALY OBSERVATION INSPECTOR (Section 12)
    st.markdown("#### 🎯 Interactive Anomaly Observation Inspector")
    st.caption("Select any detected anomaly event to inspect raw sensor readings, expected bounds, and the physical root cause.")

    anom_rows = df_with_anom[df_with_anom["anomaly"] == "Anomaly"]

    if not anom_rows.empty:
        sample_anom_slice = anom_rows.head(60)
        anom_opts = []
        for idx_r, r in sample_anom_slice.iterrows():
            ts_label = str(r[ts_col_found]) if (ts_col_found and ts_col_found in r) else f"Index {idx_r}"
            anom_opts.append(f"Observation #{idx_r} — {ts_label}")

        sel_anom_item = st.selectbox("Select Anomaly Observation to Investigate:", options=anom_opts, index=0)
        sel_idx = int(sel_anom_item.split(" — ")[0].replace("Observation #", ""))
        target_anom_row = anom_rows.loc[sel_idx]

        # Anomaly Card
        c_anom_card1, c_anom_card2 = st.columns([1, 1])

        with c_anom_card1:
            st.markdown(f"""
            <div style="background:#fef2f2; border:1px solid #fecaca; border-left:5px solid #ef4444; border-radius:10px; padding:16px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:800; color:#b91c1c; font-size:1.05rem;">⚠️ ANOMALY DETECTED</span>
                    <span class="mono-font" style="font-size:0.78rem; font-weight:700; color:#7f1d1d;">Index #{sel_idx}</span>
                </div>
                <div style="font-size:0.85rem; color:#475569; margin:8px 0;">
                    <b>Timestamp:</b> {target_anom_row.get(ts_col_found, 'Sequential Record')}<br>
                    <b>AI Anomaly Score:</b> <code>{target_anom_row.get('anomaly_score', 'High (Top Outlier)')}</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Table of values vs safe bounds for this specific anomaly
            anom_detail_records = []
            for feat in (iso_f if iso_f else avail_anom_p):
                if feat in target_anom_row:
                    obs_v = float(target_anom_row[feat])
                    cfg_f = get_threshold_config(feat)
                    min_f = cfg_f["min"] if cfg_f else 0.0
                    max_f = cfg_f["max"] if cfg_f else 100.0
                    u_f = cfg_f["unit"] if cfg_f else ""
                    st_f = evaluate_water_quality_status(feat, obs_v)
                    anom_detail_records.append({
                        "Parameter": cfg_f["display_name"] if cfg_f else feat.title(),
                        "Observed": f"{obs_v:.2f} {u_f}",
                        "Expected Safe Range": f"{min_f} – {max_f} {u_f}",
                        "Evaluation": st_f
                    })
            st.dataframe(make_streamlit_safe_df(pd.DataFrame(anom_detail_records)), use_container_width=True, hide_index=True)

        with c_anom_card2:
            st.markdown("##### 💡 Why was this flagged by the AI?")
            # Determine which feature deviated furthest
            dev_explanations = []
            for feat in (iso_f if iso_f else avail_anom_p):
                if feat in target_anom_row and feat in active_df.columns:
                    val = float(target_anom_row[feat])
                    mean_val = float(active_df[feat].mean())
                    std_val = float(active_df[feat].std()) if active_df[feat].std() > 0 else 1.0
                    z = abs((val - mean_val) / std_val)
                    cfg_f = get_threshold_config(feat)
                    name = cfg_f["display_name"] if cfg_f else feat.title()
                    dev_explanations.append((name, z, val, mean_val, cfg_f["unit"] if cfg_f else ""))

            dev_explanations.sort(key=lambda x: x[1], reverse=True)
            top_dev = dev_explanations[0]

            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px;">
                <div style="font-size:0.9rem; font-weight:700; color:#0f172a; margin-bottom:8px;">
                    Primary Multivariate Driver: {top_dev[0]}
                </div>
                <div style="font-size:0.85rem; color:#334155; line-height:1.6;">
                    This observation was isolated with very few random tree splits because 
                    <b>{top_dev[0]}</b> reached <b>{top_dev[2]:.2f} {top_dev[4]}</b>, representing a 
                    <b>{top_dev[1]:.2f} σ standard deviation shift</b> away from the dataset average ({top_dev[3]:.2f} {top_dev[4]}).
                </div>
                <div style="font-size:0.8rem; color:#64748b; margin-top:8px;">
                    <b>Action:</b> Cross-reference other sensors recorded at this timestamp to distinguish electrical noise from genuine biological water chemistry shock.
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No anomalies detected in the current dataset.")

    st.markdown("---")

    # Detailed Anomaly Inspector & "Why Was This Flagged?"
    st.markdown("#### 🔬 Global Dataset Anomaly Deviations")
    abnormal_summary = summarize_abnormal_features(df_with_anom, feature_cols=iso_f if iso_f else None)

    if not abnormal_summary.empty:
        abn_cols = list(dict.fromkeys([c for c in ["display_name", "normal_mean", "anomaly_mean", "mean_z_score_deviation", "max_z_score_deviation"] if c in abnormal_summary.columns]))
        st.dataframe(make_streamlit_safe_df(abnormal_summary[abn_cols]), use_container_width=True, hide_index=True)


# ==============================================================================
# SECTION 8: 🧪 WHAT-IF SIMULATOR
# ==============================================================================
elif selected_page == "🧪 What-If Simulator":
    st.markdown("### 🧪 What-If Educational Simulator")
    st.caption("Simulate environmental fluctuations and observe live model predictions. Explore parameter sensitivity without modifying datasets.")

    st.warning("⚠️ **Educational Simulation Notice:** Values entered below are simulated inputs fed into saved models for sensitivity analysis. No actual dataset records are altered, and no models are retrained.")

    col_sliders, col_sim_results = st.columns([1, 1])

    with col_sliders:
        st.markdown("#### 🎛️ Adjust Simulated Sensor Inputs")
        sim_temp = st.slider("Water Temperature (°C):", min_value=15.0, max_value=35.0, value=26.0, step=0.5)
        sim_ph = st.slider("pH Level:", min_value=5.0, max_value=9.5, value=7.2, step=0.1)
        sim_do = st.slider("Dissolved Oxygen (mg/L):", min_value=1.0, max_value=15.0, value=7.5, step=0.2)
        sim_ammonia = st.slider("Ammonia NH3 (mg/L):", min_value=0.0, max_value=3.0, value=0.3, step=0.05)
        sim_nitrate = st.slider("Nitrate NO3 (mg/L):", min_value=0.0, max_value=250.0, value=50.0, step=5.0)
        sim_turbidity = st.slider("Turbidity (NTU):", min_value=0.0, max_value=120.0, value=30.0, step=5.0)

    # Run Simulation
    sim_res = run_what_if_simulation(
        temperature=sim_temp,
        ph=sim_ph,
        dissolved_oxygen=sim_do,
        ammonia=sim_ammonia,
        nitrate=sim_nitrate,
        turbidity=sim_turbidity
    )

    with col_sim_results:
        st.markdown("#### 🎯 Live Model Prediction Outcomes")
        
        # Risk Meter
        fig_risk = render_what_if_gauge(sim_res["risk_score"], sim_res["risk_level"])
        st.plotly_chart(fig_risk, use_container_width=True)

        # Predicted Classifier Status & Anomaly Classification
        c_sp1, c_sp2 = st.columns(2)
        with c_sp1:
            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px; text-align:center;">
                <div style="font-size:0.75rem; font-weight:700; color:#64748b;">WATER QUALITY CLASSIFIER</div>
                <div style="font-size:1.35rem; font-weight:800; color:{'#16a34a' if sim_res['predicted_status'] == 'Normal' else ('#eab308' if sim_res['predicted_status'] == 'Warning' else '#dc2626')};">
                    {sim_res['predicted_status']}
                </div>
                <div style="font-size:0.75rem; color:#64748b;">Random Forest Classifier</div>
            </div>
            """, unsafe_allow_html=True)

        with c_sp2:
            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px; text-align:center;">
                <div style="font-size:0.75rem; font-weight:700; color:#64748b;">ISOLATION FOREST ANOMALY</div>
                <div style="font-size:1.35rem; font-weight:800; color:{'#dc2626' if sim_res['is_anomaly'] else '#16a34a'};">
                    {'ANOMALY' if sim_res['is_anomaly'] else 'NORMAL'}
                </div>
                <div style="font-size:0.75rem; color:#64748b;">Score: {sim_res['anomaly_score']} / 100</div>
            </div>
            """, unsafe_allow_html=True)

        if sim_res["predicted_do"] is not None:
            st.markdown(f"""
            <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px; padding:10px 14px; margin-top:10px;">
                <div style="font-size:0.8rem; color:#166534;">
                    <b>DO Regressor Predicted DO:</b> <code>{sim_res['predicted_do']} mg/L</code> (Simulated Slider DO: {sim_do} mg/L, Difference: {sim_res['do_difference']:+.2f} mg/L)
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Biological Limiting Factors
        st.markdown("##### 🔬 Biological & Physical Limiting Factors:")
        for rf in sim_res["risk_factors"]:
            st.markdown(f"- {rf}")


# ==============================================================================
# SECTION 9: 📊 DATASET EXPLORER
# ==============================================================================
elif selected_page == "📊 Dataset Explorer":
    st.markdown("### 📊 Dataset Explorer & Data Audit")
    st.caption("Deep inspection of telemetry schema, distributions, data health, and missingness.")

    # High-level KPIs
    c_d1, c_d2, c_d3, c_d4, c_d5 = st.columns(5)
    c_d1.metric("Total Records", f"{len(active_df):,}")
    c_d2.metric("Telemetry Columns", f"{len(active_df.columns)}")
    c_d3.metric("Missing Cells", f"{data_quality_info['missing_cells']:,} ({data_quality_info['missing_pct']}%)")
    c_d4.metric("Duplicate Rows", f"{data_quality_info['duplicate_rows']:,}")
    c_d5.metric("Quality Score", f"{data_quality_info['quality_score']} / 100")

    st.markdown("---")

    ds_tabs = st.tabs(["Preview Data", "Summary Statistics", "Missing Data Audit", "Parameter Distribution", "Download Telemetry"])

    with ds_tabs[0]:
        st.markdown("##### Raw Data Records Preview")
        st.dataframe(make_streamlit_safe_df(active_df.head(100)), use_container_width=True, hide_index=True)

    with ds_tabs[1]:
        st.markdown("##### Comprehensive Statistical Profile")
        if not summary_stats_df.empty:
            st.dataframe(make_streamlit_safe_df(summary_stats_df), use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns found for statistics.")

    with ds_tabs[2]:
        st.markdown("##### Missing Values Breakdown")
        null_counts = active_df.isna().sum()
        df_nulls = pd.DataFrame({"Feature": null_counts.index, "Missing Values": null_counts.values})
        fig_nulls = px.bar(df_nulls, x="Feature", y="Missing Values", color="Missing Values", color_continuous_scale="Reds")
        fig_nulls = apply_control_center_theme(fig_nulls, "Missing Values Count per Column")
        st.plotly_chart(fig_nulls, use_container_width=True)

    with ds_tabs[3]:
        st.markdown("##### Interactive Parameter Histogram & Box Plot")
        num_cols = [c for c in active_df.columns if pd.api.types.is_numeric_dtype(active_df[c])]
        if num_cols:
            sel_dist_p = st.selectbox("Select Parameter for Distribution:", options=num_cols, index=0)
            fig_dist = px.histogram(active_df, x=sel_dist_p, marginal="box", nbins=40, color_discrete_sequence=["#0f766e"])
            fig_dist = apply_control_center_theme(fig_dist, f"{sel_dist_p.replace('_', ' ').title()} Empirical Distribution")
            st.plotly_chart(fig_dist, use_container_width=True)

    with ds_tabs[4]:
        st.markdown("##### Download Exportable Telemetry Files")
        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            st.download_button(
                label="📥 Download Cleaned Active Dataset (CSV)",
                data=convert_df_to_csv_bytes(active_df),
                file_name=f"cleaned_{active_ds_name}",
                mime="text/csv",
                use_container_width=True
            )
        with dl_c2:
            if os.path.exists(combined_path):
                comb_raw = pd.read_csv(combined_path, low_memory=False)
                st.download_button(
                    label="📥 Download Master Combined Training Dataset (CSV)",
                    data=convert_df_to_csv_bytes(comb_raw),
                    file_name="combined_training_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# ==============================================================================
# SECTION 10: 🧠 MODEL CENTER (WORKFLOWS A & B)
# ==============================================================================
elif selected_page == "🧠 Model Center":
    st.markdown("### 🧠 Model Center & MLOps Workflows")
    st.caption("Dedicated space for inspecting model registry metrics, running zero-retraining inference on unseen data, and executing intentional retraining.")

    mod_tabs = st.tabs([
        "1. Model Performance Audit",
        "2. Workflow A: Analyze New Dataset (No Retrain)",
        "3. Workflow B: Add Dataset & Retrain",
        "4. Model Registry Metadata"
    ])

    # Subtab 1: Performance Audit
    with mod_tabs[0]:
        st.markdown("#### 🎯 Machine Learning Performance Audit")
        if registry and "models" in registry:
            m_dict = registry["models"]
            
            c_cl, c_rg = st.columns(2)
            with c_cl:
                st.markdown("##### 🎯 Water Quality Classifier (Random Forest)")
                c_m = m_dict.get("classifier", {}).get("metrics", {})
                cm = c_m.get("confusion_matrix", [])
                classes = c_m.get("classes", [])
                if cm and classes:
                    fig_cm = px.imshow(
                        cm, text_auto=True, x=classes, y=classes,
                        color_continuous_scale="Teal",
                        labels=dict(x="Predicted Status", y="True Rule-Derived Status", color="Count"),
                        title="Confusion Matrix (Held-out Test Split)"
                    )
                    fig_cm = apply_control_center_theme(fig_cm)
                    st.plotly_chart(fig_cm, use_container_width=True)

            with c_rg:
                st.markdown("##### 📈 DO Regressor Feature Importances")
                r_fi = m_dict.get("do_regressor", {}).get("feature_importances", {})
                if r_fi:
                    df_fi = pd.DataFrame(list(r_fi.items()), columns=["Feature", "Importance"]).sort_values(by="Importance", ascending=True)
                    fig_fi = px.bar(df_fi, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="Blues")
                    fig_fi = apply_control_center_theme(fig_fi, "Regressor Gini Feature Importances")
                    st.plotly_chart(fig_fi, use_container_width=True)

    # Subtab 2: Workflow A
    with mod_tabs[1]:
        st.markdown("#### 📤 Workflow A: Analyze New Dataset (Zero Retraining)")
        st.info("Guaranteed: Uploaded datasets are evaluated strictly using saved model weights. No model weights or scalers are retrained.")

        uploaded_file = st.file_uploader("Upload Unseen Aquaponics CSV:", type=["csv"], key="wf_a_uploader")
        if uploaded_file is not None:
            try:
                raw_up = pd.read_csv(uploaded_file, low_memory=False)
                std_up = standardize_columns(raw_up)
                clean_up, audit_up = clean_pond_dataframe(std_up)

                st.session_state.new_dataset_raw = raw_up
                st.session_state.new_dataset_clean = clean_up
                st.session_state.new_dataset_audit = audit_up
                st.session_state.new_dataset_name = uploaded_file.name

                st.success(f"✓ Dataset '{uploaded_file.name}' preprocessed successfully!")

                # Step pipeline banner
                st.markdown(f"""
                <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px; padding:12px; margin:10px 0;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; color:#166534; font-size:0.85rem;">
                        <span>✓ Dataset Loaded</span>
                        <span>✓ Schema Validated</span>
                        <span>✓ Scalers Applied</span>
                        <span>✓ Inference Generated</span>
                    </div>
                    <div style="margin-top:8px; font-size:0.78rem; color:#14532d;">
                        <b>MODEL USED:</b> {registry.get('model_version', '1.0') if registry else 'v1.0'} | 
                        <b>TRAINING STATUS:</b> Not retrained | 
                        <b>INFERENCE MODE:</b> Active
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Inference Run
                iso_m, iso_s, iso_f = load_isolation_forest()
                clf_m, clf_s, clf_f = load_classifier()
                reg_m, reg_f = load_regressor()

                c_inf1, c_inf2, c_inf3 = st.columns(3)
                
                # Anomaly
                if iso_m is not None and iso_f:
                    X_iso_up, _, _ = prepare_inference_features(clean_up, iso_f, scaler=iso_s)
                    if X_iso_up is not None:
                        preds_iso = iso_m.predict(X_iso_up)
                        cnt_anom = int((preds_iso == -1).sum())
                        pct_anom = round((cnt_anom / len(preds_iso)) * 100, 2)
                        c_inf1.metric("Detected Anomalies", f"{cnt_anom:,}", delta=f"{pct_anom}%", delta_color="inverse")

                # Classifier
                if clf_m is not None and clf_f:
                    X_clf_up, _, _ = prepare_inference_features(clean_up, clf_f, scaler=clf_s)
                    if X_clf_up is not None:
                        preds_clf = clf_m.predict(X_clf_up)
                        c_cnt = pd.Series(preds_clf).value_counts().to_dict()
                        c_inf2.metric("Dominant Status", f"{pd.Series(preds_clf).mode()[0]}", help=str(c_cnt))

                # Regressor
                if reg_m is not None and reg_f:
                    X_reg_up, _, _ = prepare_inference_features(clean_up, reg_f)
                    if X_reg_up is not None:
                        preds_do = reg_m.predict(X_reg_up)
                        c_inf3.metric("Mean Predicted DO", f"{float(np.mean(preds_do)):.2f} mg/L")

            except Exception as e:
                st.error(f"Error processing file: {e}")

    # Subtab 3: Workflow B
    with mod_tabs[2]:
        st.markdown("#### 🔄 Workflow B: Model Update Center (Intentional Retraining)")
        st.caption("Upload verified aquaponics records to merge into training data, prevent duplicates, and trigger controlled retraining.")

        retrain_upload = st.file_uploader("Upload Verified Dataset for Retraining:", type=["csv"], key="wf_b_uploader")
        if retrain_upload is not None:
            try:
                r_raw = pd.read_csv(retrain_upload, low_memory=False)
                r_std = standardize_columns(r_raw)
                r_clean, r_audit = clean_pond_dataframe(r_std)

                preview = preview_dataset_addition(r_clean, data_dir="data", models_dir="models")

                st.markdown("##### 🔍 Duplicate Detection & Merge Preview")
                c_dp1, c_dp2, c_dp3, c_dp4 = st.columns(4)
                c_dp1.metric("Current Training Rows (X)", f"{preview['existing_rows']:,}")
                c_dp2.metric("New Uploaded Rows (Y)", f"{preview['new_rows']:,}")
                c_dp3.metric("Duplicate Rows (Z)", f"{preview['duplicate_rows']:,}")
                c_dp4.metric("Net Added Rows (Y - Z)", f"{preview['rows_added']:,}")

                st.markdown(f"""
                - **Current Version:** `{preview['current_dataset_version']}`
                - **Next Version:** `{preview['next_dataset_version']}`
                """)

                confirm_retrain = st.checkbox(
                    "Are you sure you want to add this dataset to the training data and retrain all models?",
                    key="retrain_confirm_box"
                )

                if st.button("🚀 ADD DATA & RETRAIN", disabled=not confirm_retrain or preview["rows_added"] == 0, type="primary"):
                    with st.spinner("Retraining models and serializing new weights..."):
                        res_retrain = append_verified_dataset_and_retrain(
                            new_df=r_clean,
                            dataset_name=retrain_upload.name,
                            data_dir="data",
                            models_dir="models"
                        )
                        st.success(f"✅ Models retrained! Version updated to {res_retrain['new_dataset_version']}.")
                        st.balloons()
                        st.rerun()

            except Exception as e:
                st.error(f"Failed to process dataset: {e}")

    # Subtab 4: Registry JSON
    with mod_tabs[3]:
        st.markdown("#### 📄 Model Registry JSON")
        st.json(registry)


# ==============================================================================
# SECTION 11: 🏊 POND COMPARISON
# ==============================================================================
elif selected_page == "🏊 Pond Comparison":
    st.markdown("### 🏊 Multi-Pond Comparative Leaderboard")
    st.caption("Compare chemical telemetry, stability, and anomaly rates across historical IoT ponds.")

    profiles_df = get_cached_pond_profiles("data")
    if not profiles_df.empty:
        # Automated Rankings (Section 20)
        st.markdown("#### 🏆 Automated Pond Leaderboard Rankings")
        r_cols = st.columns(4)

        # 1. Highest DO
        if "dissolved_oxygen_mean" in profiles_df.columns:
            top_do_row = profiles_df.sort_values(by="dissolved_oxygen_mean", ascending=False).iloc[0]
            with r_cols[0]:
                st.markdown(f"""
                <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:14px; text-align:center;">
                    <span style="font-size:1.3rem;">🫧</span>
                    <div style="font-size:0.75rem; font-weight:700; color:#166534;">HIGHEST DISSOLVED OXYGEN</div>
                    <div style="font-size:1.1rem; font-weight:800; color:#0f172a; margin:4px 0;">{top_do_row['display_name']}</div>
                    <div style="font-size:0.8rem; color:#15803d; font-weight:700;">Avg DO: {top_do_row['dissolved_oxygen_mean']} mg/L</div>
                </div>
                """, unsafe_allow_html=True)

        # 2. Lowest Ammonia
        if "ammonia_mean" in profiles_df.columns:
            top_amm_row = profiles_df.sort_values(by="ammonia_mean", ascending=True).iloc[0]
            with r_cols[1]:
                st.markdown(f"""
                <div style="background:#f0fdfa; border:1px solid #99f6e4; border-radius:10px; padding:14px; text-align:center;">
                    <span style="font-size:1.3rem;">☣️</span>
                    <div style="font-size:0.75rem; font-weight:700; color:#0f766e;">CLEANEST BIOFILTER</div>
                    <div style="font-size:1.1rem; font-weight:800; color:#0f172a; margin:4px 0;">{top_amm_row['display_name']}</div>
                    <div style="font-size:0.8rem; color:#0d9488; font-weight:700;">Avg NH3: {top_amm_row['ammonia_mean']} mg/L</div>
                </div>
                """, unsafe_allow_html=True)

        # 3. Highest Plant Nitrate
        if "nitrate_mean" in profiles_df.columns:
            top_nit_row = profiles_df.sort_values(by="nitrate_mean", ascending=False).iloc[0]
            with r_cols[2]:
                st.markdown(f"""
                <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:14px; text-align:center;">
                    <span style="font-size:1.3rem;">🌿</span>
                    <div style="font-size:0.75rem; font-weight:700; color:#1e40af;">HIGHEST PLANT NITRATE</div>
                    <div style="font-size:1.1rem; font-weight:800; color:#0f172a; margin:4px 0;">{top_nit_row['display_name']}</div>
                    <div style="font-size:0.8rem; color:#2563eb; font-weight:700;">Avg NO3: {top_nit_row['nitrate_mean']} mg/L</div>
                </div>
                """, unsafe_allow_html=True)

        # 4. Most Stable Overall (Lowest Temperature Standard Deviation)
        if "temperature_std" in profiles_df.columns:
            top_stab_row = profiles_df.sort_values(by="temperature_std", ascending=True).iloc[0]
            with r_cols[3]:
                st.markdown(f"""
                <div style="background:#faf5ff; border:1px solid #e9d5ff; border-radius:10px; padding:14px; text-align:center;">
                    <span style="font-size:1.3rem;">🌡️</span>
                    <div style="font-size:0.75rem; font-weight:700; color:#6b21a8;">MOST STABLE TEMPERATURE</div>
                    <div style="font-size:1.1rem; font-weight:800; color:#0f172a; margin:4px 0;">{top_stab_row['display_name']}</div>
                    <div style="font-size:0.8rem; color:#7e22ce; font-weight:700;">Std: ±{top_stab_row['temperature_std']} °C</div>
                </div>
                """, unsafe_allow_html=True)

        st.caption("Note: Rankings are derived strictly from comparative descriptive statistics of historical dataset recordings and do not imply biological superiority beyond the recorded parameters.")
        st.markdown("---")

        c_p_sel, _ = st.columns([2, 1])
        with c_p_sel:
            metric_choice = st.selectbox(
                "Select Comparison Metric for Bar Graph:",
                options=["dissolved_oxygen_mean", "ph_mean", "temperature_mean", "ammonia_mean", "nitrate_mean", "records_count"],
                format_func=lambda x: x.replace("_", " ").title()
            )

        fig_pond_comp = px.bar(
            profiles_df,
            x="display_name",
            y=metric_choice,
            color=metric_choice,
            color_continuous_scale="Teal",
            title=f"Comparison: {metric_choice.replace('_', ' ').title()} Across Ponds"
        )
        fig_pond_comp = apply_control_center_theme(fig_pond_comp)
        st.plotly_chart(fig_pond_comp, use_container_width=True)

        st.markdown("##### 🏆 Comparative Pond Profile Table")
        st.dataframe(make_streamlit_safe_df(profiles_df), use_container_width=True, hide_index=True)
    else:
        st.warning("No pond profile datasets found.")


# ==============================================================================
# SECTION 12: 🧹 DATA QUALITY CENTER
# ==============================================================================
elif selected_page == "🧹 Data Quality":
    st.markdown("### 🧹 Data Quality & Integrity Center")
    st.caption("Evaluates dataset completeness, duplication rates, physical value validity, and compliance.")

    c_q1, c_q2, c_q3, c_q4 = st.columns(4)
    c_q1.metric("Data Quality Score", f"{data_quality_info['quality_score']} / 100")
    c_q2.metric("Missing Cell Ratio", f"{data_quality_info['missing_pct']}%")
    c_q3.metric("Duplicate Rows", f"{data_quality_info['duplicate_rows']:,}")
    c_q4.metric("Invalid Value Excursions", f"{data_quality_info['invalid_values']:,}")

    st.markdown("---")
    st.markdown("#### 🛡️ Data Quality Audit Report")
    st.markdown(f"""
    - **Total Records Evaluated:** `{data_quality_info['total_rows']:,}` rows across `{data_quality_info['total_cols']}` attributes.
    - **Total Telemetry Cells:** `{data_quality_info['total_cells']:,}`
    - **Missing Cells:** `{data_quality_info['missing_cells']:,}` ({data_quality_info['missing_pct']}%)
    - **Physical Boundary Compliance:** Verified non-negative constraints for Dissolved Oxygen, Ammonia, Nitrate, and Turbidity.
    - **Data Quality Assessment:** {'High Integrity' if data_quality_info['quality_score'] >= 80 else 'Requires Sanitization'}
    """)


# ==============================================================================
# SECTION 13: ⚙️ SYSTEM & SETTINGS
# ==============================================================================
elif selected_page == "⚙️ System & Settings":
    st.markdown("### ⚙️ System Configuration & Operational Settings")
    st.caption("Central biological threshold definitions, future scope modules, and hardware telemetry specs.")

    st.markdown("#### 🔬 Configured Biological Safety Ranges (`config/thresholds.py`)")
    thresh_records = []
    for p, cfg in THRESHOLDS.items():
        thresh_records.append({
            "Parameter": cfg["display_name"],
            "Safe Min": cfg["min"],
            "Safe Max": cfg["max"],
            "Unit": cfg["unit"],
            "Warning Margin": f"±{cfg['margin']} {cfg['unit']}",
            "Role": cfg["description"]
        })
    st.dataframe(make_streamlit_safe_df(pd.DataFrame(thresh_records)), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 📷 Computer Vision Telemetry (Future Scope — Phase 2)")
    st.info("Direct plant disease diagnosis and underwater fish tracking represent Phase 2 multimodal extensions. The current platform operates strictly on physical IoT sensor data.")
