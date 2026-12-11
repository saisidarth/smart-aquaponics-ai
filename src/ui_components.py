"""src/ui_components.py

Modern UI component renderers and Plotly visualizers for the
AI Smart Aquaponics Control Center.

Features:
- Dark/Modern IoT Control Center Styling CSS
- Circular System Health Ring / Gauges
- Interactive IoT Timeseries with Shaded Safe Bands
- Sparklines for Live Parameter Cards
- Multi-Parameter Scatter Cockpit & Correlation Heatmaps
- Dual-Axis Nutrient Balance Charts
- Anomaly Explorer Timeline & Drill-Down Visuals
- Actual vs Predicted Regression Evaluation Charts
- Risk & Simulator Gauges
"""

from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

from config.thresholds import THRESHOLDS, get_threshold_config, evaluate_water_quality_status


# ==============================================================================
# MODERN CONTROL ROOM CSS
# ==============================================================================
CONTROL_CENTER_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre, .mono-font {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 1.6rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1400px;
    }

    /* Top Command Header */
    .control-header {
        background: linear-gradient(135deg, #091524 0%, #0c213b 50%, #0d2e3d 100%);
        border: 1px solid rgba(14, 165, 233, 0.25);
        border-radius: 14px;
        padding: 22px 28px;
        margin-bottom: 20px;
        box-shadow: 0 8px 30px rgba(2, 6, 23, 0.4);
        position: relative;
        overflow: hidden;
    }
    .control-header::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #10b981, #06b6d4, #3b82f6, #8b5cf6);
    }
    .control-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .control-header p {
        margin: 6px 0 0 0;
        font-size: 0.95rem;
        color: #94a3b8;
    }

    /* System Telemetry Micro-Bar */
    .telemetry-micro-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 16px;
        margin-top: 14px;
        padding-top: 14px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        font-size: 0.82rem;
    }
    .telemetry-item {
        display: flex;
        align-items: center;
        gap: 6px;
        color: #cbd5e1;
    }
    .telemetry-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-healthy { background-color: #10b981; box-shadow: 0 0 8px #10b981; }
    .dot-warning { background-color: #f59e0b; box-shadow: 0 0 8px #f59e0b; }
    .dot-critical { background-color: #ef4444; box-shadow: 0 0 8px #ef4444; }

    /* Control Cards */
    .ctrl-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .ctrl-card:hover {
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }

    /* Live Parameter KPI Card */
    .param-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        position: relative;
        overflow: hidden;
        transition: transform 0.15s ease, border-color 0.15s ease;
        height: 100%;
    }
    .param-card:hover {
        transform: translateY(-2px);
        border-color: #0284c7;
    }
    .param-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .param-card-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .param-card-val {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        margin: 4px 0;
        line-height: 1.2;
    }
    .param-card-unit {
        font-size: 0.82rem;
        color: #64748b;
        font-weight: 500;
    }
    .param-card-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px dashed #f1f5f9;
    }

    /* AI Insight Callout Card */
    .ai-summary-card {
        background: linear-gradient(135deg, #f0fdfa 0%, #e0f2fe 100%);
        border: 1px solid #99f6e4;
        border-left: 5px solid #0d9488;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .ai-summary-card h4 {
        margin: 0 0 8px 0;
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f766e;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .ai-summary-body {
        font-size: 0.94rem;
        color: #134e4a;
        line-height: 1.5;
        margin-bottom: 12px;
    }
    .ai-summary-meta {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 12px;
        background: rgba(255, 255, 255, 0.7);
        border-radius: 8px;
        padding: 10px 14px;
        border: 1px solid rgba(13, 148, 136, 0.15);
    }
    .ai-meta-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
    }
    .ai-meta-val {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* Alert Items */
    .alert-card-critical {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #ef4444;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .alert-card-warning {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .alert-card-normal {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #10b981;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }

    /* Pipeline Stage Node */
    .pipeline-node {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        transition: all 0.2s ease;
    }
    .pipeline-node:hover {
        border-color: #0284c7;
        transform: translateY(-2px);
    }
    .pipeline-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #0f172a;
    }
    .pipeline-sub {
        font-size: 0.72rem;
        color: #64748b;
        margin-top: 2px;
    }

    /* Badges */
    .badge-status {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .badge-normal {
        background: #dcfce7;
        color: #15803d;
        border: 1px solid #86efac;
    }
    .badge-warning {
        background: #fef9c3;
        color: #a16207;
        border: 1px solid #fde047;
    }
    .badge-critical {
        background: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fca5a5;
    }

    /* Explanation Collapsible */
    .edu-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 8px 0;
        font-size: 0.85rem;
        color: #334155;
    }

    /* Custom Radio for clean sidebar */
    div[data-testid="stSidebar"] div[data-baseweb="radio"] label {
        padding: 8px 12px;
        border-radius: 8px;
        transition: background 0.15s ease;
    }
    div[data-testid="stSidebar"] div[data-baseweb="radio"] label:hover {
        background: rgba(14, 165, 233, 0.08);
    }
</style>
"""


# ==============================================================================
# PLOTLY MODERN THEME STYLER
# ==============================================================================
def apply_control_center_theme(fig: go.Figure, title: Optional[str] = None) -> go.Figure:
    """Applies a crisp modern aesthetic to Plotly figures."""
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, -apple-system, sans-serif", size=11, color="#334155"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=40, r=30, t=50 if title else 20, b=40),
        xaxis=dict(
            showgrid=True,
            gridcolor="#f1f5f9",
            linecolor="#cbd5e1",
            tickfont=dict(color="#64748b", size=10)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#f1f5f9",
            linecolor="#cbd5e1",
            tickfont=dict(color="#64748b", size=10)
        ),
        hoverlabel=dict(
            bgcolor="#0f172a",
            font_size=11,
            font_color="#ffffff",
            font_family="Plus Jakarta Sans, sans-serif"
        )
    )
    if title:
        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                font=dict(size=14, color="#0f172a"),
                x=0.01,
                y=0.97
            )
        )
    return fig


# ==============================================================================
# 1. SYSTEM HEALTH RING & COMPONENT BREAKDOWN GAUGE
# ==============================================================================
def render_system_health_ring(health_dict: Dict[str, Any], height: int = 240) -> go.Figure:
    """
    Renders the dynamic Aquaponics System Health Gauge Ring with component breakdown.
    Calculated strictly from real telemetry:
    - Water Quality
    - Sensor Stability
    - ML Anomaly Status
    - Data Quality
    """
    score = health_dict.get("score", 90)
    color = health_dict.get("color", "#10b981")
    bd = health_dict.get("breakdown", {})

    hover_text = (
        f"<b>Aquaponics Health: {score}%</b><br>"
        f"● Water Quality: {bd.get('water_quality', 0)}%<br>"
        f"● Sensor Stability: {bd.get('sensor_stability', 0)}%<br>"
        f"● ML Anomaly Status: {bd.get('anomaly_status', 0)}%<br>"
        f"● Data Quality: {bd.get('data_quality', 0)}%"
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(
            suffix=" / 100",
            font=dict(size=28, color="#0f172a", family="Plus Jakarta Sans")
        ),
        title=dict(
            text=f"<b>SYSTEM HEALTH</b><br><span style='font-size:0.75rem; color:#64748b;'>{health_dict.get('status', 'HEALTHY')}</span>",
            font=dict(size=13, color="#0f172a")
        ),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor="#94a3b8", tickvals=[0, 25, 50, 75, 100]),
            bar=dict(color=color, thickness=0.35),
            bgcolor="#f1f5f9",
            borderwidth=1,
            bordercolor="#e2e8f0",
            steps=[
                dict(range=[0, 65], color="rgba(239, 68, 68, 0.12)"),
                dict(range=[65, 85], color="rgba(245, 158, 11, 0.12)"),
                dict(range=[85, 100], color="rgba(16, 185, 129, 0.12)")
            ],
            threshold=dict(
                line=dict(color="#0f172a", width=2),
                thickness=0.8,
                value=score
            )
        )
    ))

    fig.update_layout(
        height=height,
        margin=dict(l=25, r=25, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans")
    )
    return fig


# ==============================================================================
# 2. MINI SPARKLINE FOR KPI CARDS
# ==============================================================================
def render_sparkline(series: pd.Series, color: str = "#0f766e", height: int = 40) -> go.Figure:
    """Renders a minimalist sparkline chart without axes for KPI metric cards."""
    if series.empty or len(series) < 2:
        fig = go.Figure()
        fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0))
        return fig

    # Downsample if long
    step = max(1, len(series) // 30)
    sub = series.iloc[::step]

    fig = go.Figure(go.Scatter(
        y=sub.values,
        mode="lines",
        line=dict(color=color, width=1.6),
        hoverinfo="none"
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False, showgrid=False),
        yaxis=dict(visible=False, showgrid=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


# ==============================================================================
# 3. INTERACTIVE IOT TIMESERIES WITH NORMAL / WARNING / CRITICAL BANDS
# ==============================================================================
def render_iot_timeseries(
    df: pd.DataFrame,
    parameter: str,
    time_window: str = "All data",
    timestamp_col: Optional[str] = "timestamp"
) -> go.Figure:
    """
    Renders an interactive IoT time-series chart with:
    - Safe normal background band (green)
    - Warning margin bounds (amber)
    - Critical boundary lines (red)
    - Zoom, Pan, Hover, and Range Slider
    """
    cfg = get_threshold_config(parameter)
    disp = cfg["display_name"] if cfg else parameter.replace("_", " ").title()
    unit = cfg["unit"] if cfg else ""
    safe_min = cfg["min"] if cfg else 0.0
    safe_max = cfg["max"] if cfg else 100.0
    margin = cfg["margin"] if cfg else 5.0

    if parameter not in df.columns or df[parameter].dropna().empty:
        fig = go.Figure()
        fig.add_annotation(text=f"Sensor data unavailable for {disp}", showarrow=False, font=dict(size=14, color="#94a3b8"))
        return apply_control_center_theme(fig, f"{disp} Telemetry")

    # Filter by time window
    df_plot = df.copy()
    if timestamp_col and timestamp_col in df_plot.columns and pd.api.types.is_datetime64_any_dtype(df_plot[timestamp_col]):
        df_plot = df_plot.sort_values(by=timestamp_col)
        max_ts = df_plot[timestamp_col].max()
        if time_window == "Last 24 observations":
            df_plot = df_plot.tail(24)
        elif time_window == "Last 7 days":
            cutoff = max_ts - pd.Timedelta(days=7)
            df_plot = df_plot[df_plot[timestamp_col] >= cutoff]
        elif time_window == "Last 30 days":
            cutoff = max_ts - pd.Timedelta(days=30)
            df_plot = df_plot[df_plot[timestamp_col] >= cutoff]
    else:
        if time_window == "Last 24 observations":
            df_plot = df_plot.tail(24)
        elif time_window == "Last 7 days":
            df_plot = df_plot.tail(min(len(df_plot), 500))
        elif time_window == "Last 30 days":
            df_plot = df_plot.tail(min(len(df_plot), 2500))

    # Downsample for 60fps rendering if still huge
    step = max(1, len(df_plot) // 2000)
    sub = df_plot.iloc[::step]
    x_vals = sub[timestamp_col] if (timestamp_col and timestamp_col in sub.columns) else sub.index

    fig = go.Figure()

    # 1. Shaded Safe Band
    fig.add_hrect(
        y0=safe_min, y1=safe_max,
        fillcolor="rgba(16, 185, 129, 0.09)",
        line_width=0,
        annotation_text="Safe Optimal Range",
        annotation_position="bottom right",
        annotation_font=dict(size=9, color="#059669")
    )

    # 2. Reference Lines for Safe Bounds
    fig.add_hline(y=safe_min, line_dash="dash", line_color="#10b981", line_width=1.2)
    fig.add_hline(y=safe_max, line_dash="dash", line_color="#10b981", line_width=1.2)

    # 3. Warning Bounds
    warn_low = safe_min - margin
    warn_high = safe_max + margin
    if warn_low > 0:
        fig.add_hline(y=warn_low, line_dash="dot", line_color="#f59e0b", line_width=1.0)
    fig.add_hline(y=warn_high, line_dash="dot", line_color="#f59e0b", line_width=1.0)

    # 4. Main Telemetry Line
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=sub[parameter],
        mode="lines",
        name=f"{disp} ({unit})",
        line=dict(color="#0284c7", width=2.0),
        hovertemplate=f"<b>{disp}</b>: %{{y:.2f}} {unit}<br>Time: %{{x}}<extra></extra>"
    ))

    # Calculate dynamic Y-axis bounds to keep bands visible
    p_min = float(sub[parameter].min())
    p_max = float(sub[parameter].max())
    y_floor = min(p_min * 0.9, warn_low * 0.95 if warn_low > 0 else 0)
    y_ceil = max(p_max * 1.05, warn_high * 1.05)

    fig = apply_control_center_theme(fig, f"{disp} IoT Telemetry Trend & Safe Operating Envelopes")
    fig.update_layout(
        height=420,
        yaxis=dict(title=f"{disp} ({unit})", range=[y_floor, y_ceil]),
        xaxis=dict(title="Telemetry Timeline", rangeslider=dict(visible=True, thickness=0.06)),
        hovermode="x unified"
    )
    return fig


# ==============================================================================
# 4. WATER QUALITY COCKPIT SCATTER & CORRELATION
# ==============================================================================
def render_cockpit_scatter_pair(
    df: pd.DataFrame,
    pair_name: str = "pH vs DO"
) -> go.Figure:
    """
    Renders scientific parameter relationship scatter plots:
    - pH vs DO
    - Temperature vs DO
    - Ammonia vs Nitrate
    - Temperature vs Ammonia
    """
    configs = {
        "pH vs DO": ("ph", "dissolved_oxygen", "temperature"),
        "Temperature vs DO": ("temperature", "dissolved_oxygen", "ph"),
        "Ammonia vs Nitrate": ("ammonia", "nitrate", "ph"),
        "Temperature vs Ammonia": ("temperature", "ammonia", "dissolved_oxygen")
    }

    if pair_name not in configs:
        pair_name = "pH vs DO"

    x_col, y_col, color_col = configs[pair_name]

    if x_col not in df.columns or y_col not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text=f"Columns {x_col} and/or {y_col} unavailable.", showarrow=False)
        return apply_control_center_theme(fig)

    # Subsample for snappy rendering
    step = max(1, len(df) // 1500)
    df_sub = df.iloc[::step].dropna(subset=[x_col, y_col])

    c_var = color_col if (color_col in df_sub.columns and pd.api.types.is_numeric_dtype(df_sub[color_col])) else None

    fig = px.scatter(
        df_sub,
        x=x_col,
        y=y_col,
        color=c_var,
        color_continuous_scale="Teal",
        labels={
            x_col: get_threshold_config(x_col)["display_name"] if get_threshold_config(x_col) else x_col.title(),
            y_col: get_threshold_config(y_col)["display_name"] if get_threshold_config(y_col) else y_col.title(),
            color_col: get_threshold_config(color_col)["display_name"] if get_threshold_config(color_col) else color_col.title()
        },
        template="plotly_white"
    )

    fig = apply_control_center_theme(fig, f"Biochemical Coupling: {pair_name}")
    fig.update_layout(height=380)
    fig.update_traces(marker=dict(size=5, opacity=0.75))
    return fig


def render_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Renders Pearson correlation matrix across water chemistry and nutrients."""
    cols = [c for c in ["temperature", "ph", "dissolved_oxygen", "ammonia", "nitrate", "turbidity"] if c in df.columns]
    if len(cols) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient numeric sensor columns for correlation.", showarrow=False)
        return apply_control_center_theme(fig)

    corr = df[cols].corr()
    labels = [get_threshold_config(c)["display_name"] if get_threshold_config(c) else c.title() for c in cols]

    fig = px.imshow(
        corr,
        x=labels,
        y=labels,
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        text_auto=".2f",
        labels=dict(color="Correlation r")
    )
    fig = apply_control_center_theme(fig, "Cross-Parameter Telemetry Correlation Matrix")
    fig.update_layout(height=380)
    return fig


# ==============================================================================
# 5. DUAL-AXIS NUTRIENT TIMELINE (NITRATE VS AMMONIA)
# ==============================================================================
def render_nutrient_dual_axis(df: pd.DataFrame, timestamp_col: Optional[str] = "timestamp") -> go.Figure:
    """
    Renders the dual-axis nutrient balance chart showing Nitrate ($NO_3^-$) on Y1
    and toxic Ammonia ($NH_3/NH_4^+$) on Y2 with biological thresholds.
    """
    has_nitrate = "nitrate" in df.columns and df["nitrate"].notna().any()
    has_ammonia = "ammonia" in df.columns and df["ammonia"].notna().any()

    if not has_nitrate and not has_ammonia:
        fig = go.Figure()
        fig.add_annotation(text="Nutrient telemetry (Nitrate / Ammonia) unavailable in this pond.", showarrow=False)
        return apply_control_center_theme(fig)

    step = max(1, len(df) // 2000)
    sub = df.iloc[::step]
    x_data = sub[timestamp_col] if (timestamp_col and timestamp_col in sub.columns) else sub.index

    fig = go.Figure()

    if has_nitrate:
        fig.add_trace(go.Scatter(
            x=x_data,
            y=sub["nitrate"],
            mode="lines",
            name="Nitrate NO3- (Plant Fertilizer)",
            line=dict(color="#10b981", width=2.2),
            hovertemplate="Nitrate: %{y:.2f} mg/L<extra></extra>"
        ))
        fig.add_hline(y=150.0, line_dash="dash", line_color="#10b981", annotation_text="Nitrate Safe Max (150 mg/L)")

    if has_ammonia:
        fig.add_trace(go.Scatter(
            x=x_data,
            y=sub["ammonia"],
            mode="lines",
            name="Ammonia NH3/NH4+ (Toxic Waste)",
            line=dict(color="#ef4444", width=2.0),
            yaxis="y2",
            hovertemplate="Ammonia: %{y:.2f} mg/L<extra></extra>"
        ))
        fig.add_hline(y=1.0, line_dash="dash", line_color="#ef4444", annotation_text="Ammonia Safe Max (1.0 mg/L)", yref="y2")

    fig.update_layout(
        title=dict(text="<b>Nutrient Balance & Nitrification Oxidation Dynamics</b>", font=dict(size=14, color="#0f172a"), x=0.01),
        xaxis=dict(title="Timeline", showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(
            title=dict(text="Nitrate (mg/L)", font=dict(color="#10b981")),
            tickfont=dict(color="#10b981"),
            showgrid=True,
            gridcolor="#f1f5f9"
        ),
        yaxis2=dict(
            title=dict(text="Ammonia (mg/L)", font=dict(color="#ef4444")),
            tickfont=dict(color="#ef4444"),
            overlaying="y",
            side="right",
            showgrid=False
        ),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


# ==============================================================================
# 6. ANOMALY EXPLORER TIMELINE
# ==============================================================================
def render_anomaly_investigation_chart(
    df: pd.DataFrame,
    parameter: str,
    timestamp_col: Optional[str] = "timestamp"
) -> go.Figure:
    """
    Renders an interactive anomaly investigation timeline highlighting
    multivariate anomalies detected by Isolation Forest against normal telemetry.
    """
    cfg = get_threshold_config(parameter)
    disp = cfg["display_name"] if cfg else parameter.replace("_", " ").title()
    unit = cfg["unit"] if cfg else ""

    if parameter not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text=f"Parameter {parameter} not found", showarrow=False)
        return apply_control_center_theme(fig)

    step = max(1, len(df) // 2000)
    sub = df.iloc[::step]
    x_data = sub[timestamp_col] if (timestamp_col and timestamp_col in sub.columns) else sub.index

    is_anomaly = (sub["anomaly"] == "Anomaly") if "anomaly" in sub.columns else pd.Series(False, index=sub.index)
    normal_mask = ~is_anomaly

    fig = go.Figure()

    # Normal points
    fig.add_trace(go.Scatter(
        x=x_data[normal_mask],
        y=sub.loc[normal_mask, parameter],
        mode="markers",
        name="Normal Telemetry",
        marker=dict(color="#0284c7", size=4, opacity=0.6),
        hovertemplate=f"Time: %{{x}}<br>{disp}: %{{y:.2f}} {unit}<br>Status: Normal<extra></extra>"
    ))

    # Anomalies
    if is_anomaly.any():
        fig.add_trace(go.Scatter(
            x=x_data[is_anomaly],
            y=sub.loc[is_anomaly, parameter],
            mode="markers",
            name="ML Anomaly Event",
            marker=dict(color="#ef4444", size=9, symbol="diamond", line=dict(color="#991b1b", width=1.2)),
            hovertemplate=f"Time: %{{x}}<br><b>ANOMALY DETECTED</b><br>{disp}: %{{y:.2f}} {unit}<extra></extra>"
        ))

    fig = apply_control_center_theme(fig, f"Isolation Forest Anomaly Inspector — {disp}")
    fig.update_layout(
        height=400,
        xaxis_title="Observation Timeline",
        yaxis_title=f"{disp} ({unit})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


# ==============================================================================
# 7. REGRESSION ACTUAL VS PREDICTED & RESIDUALS
# ==============================================================================
def render_actual_vs_predicted_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_size: int = 500
) -> Tuple[go.Figure, go.Figure]:
    """
    Renders:
    1. Scatter plot of Actual vs Predicted Dissolved Oxygen with 45-degree line
    2. Residual error distribution histogram
    """
    n = min(sample_size, len(y_true))
    idx = np.random.choice(len(y_true), n, replace=False) if len(y_true) > n else np.arange(len(y_true))

    yt = y_true[idx]
    yp = y_pred[idx]
    residuals = yp - yt

    # Figure 1: Scatter
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=yt,
        y=yp,
        mode="markers",
        name="Predictions",
        marker=dict(color="#0f766e", size=5, opacity=0.65),
        hovertemplate="Actual DO: %{x:.2f} mg/L<br>Predicted DO: %{y:.2f} mg/L<extra></extra>"
    ))

    # 45 degree perfect line
    min_val = min(float(yt.min()), float(yp.min()))
    max_val = max(float(yt.max()), float(yp.max()))
    fig_scatter.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        name="Ideal 1:1 Fit",
        line=dict(color="#f59e0b", dash="dash", width=1.8)
    ))

    fig_scatter = apply_control_center_theme(fig_scatter, "Ground Truth vs Predicted Dissolved Oxygen (mg/L)")
    fig_scatter.update_layout(
        height=360,
        xaxis_title="Actual Sensor DO (mg/L)",
        yaxis_title="Predicted Model DO (mg/L)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    # Figure 2: Residuals
    fig_resid = go.Figure()
    fig_resid.add_trace(go.Histogram(
        x=residuals,
        nbinsx=35,
        marker_color="#0284c7",
        opacity=0.85,
        name="Residuals (Pred - True)"
    ))
    fig_resid.add_vline(x=0.0, line_dash="dash", line_color="#ef4444", line_width=1.5)
    fig_resid = apply_control_center_theme(fig_resid, "Prediction Error (Residual) Distribution")
    fig_resid.update_layout(
        height=360,
        xaxis_title="Prediction Error (mg/L)",
        yaxis_title="Observation Count"
    )

    return fig_scatter, fig_resid


# ==============================================================================
# 8. WHAT-IF SIMULATOR RISK GAUGE
# ==============================================================================
def render_what_if_gauge(risk_score: int, risk_level: str) -> go.Figure:
    """Renders the interactive risk meter for the What-If Simulator."""
    color = "#10b981" if risk_score < 40 else ("#f59e0b" if risk_score < 75 else "#ef4444")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        number=dict(suffix=" %", font=dict(size=26, color="#0f172a")),
        title=dict(
            text=f"<b>SIMULATION RISK</b><br><span style='font-size:0.8rem; color:{color}; font-weight:700;'>{risk_level}</span>",
            font=dict(size=12, color="#0f172a")
        ),
        gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 50, 100]),
            bar=dict(color=color, thickness=0.35),
            bgcolor="#f8fafc",
            steps=[
                dict(range=[0, 40], color="rgba(16, 185, 129, 0.15)"),
                dict(range=[40, 75], color="rgba(245, 158, 11, 0.15)"),
                dict(range=[75, 100], color="rgba(239, 68, 68, 0.15)")
            ]
        )
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=35, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans")
    )
    return fig
