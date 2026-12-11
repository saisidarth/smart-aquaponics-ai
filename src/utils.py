"""src/utils.py

Presentation, formatting, Plotly theme helpers, and export utilities for the Streamlit dashboard.
"""

from typing import Dict, Any, Optional
import io
import textwrap
import pandas as pd
import plotly.graph_objects as go

def clean_html(html_str: str) -> str:
    """
    Remove leading indentation and internal blank lines from HTML strings
    so that CommonMark / Streamlit Markdown parsers never misinterpret HTML
    as indented code blocks.
    """
    lines = [line.strip() for line in textwrap.dedent(html_str).splitlines() if line.strip()]
    return "".join(lines)


def make_streamlit_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df safe for Streamlit/PyArrow display."""
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    # drop accidental CSV index / unnamed columns
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    # keep first occurrence of any duplicated column name
    df = df.loc[:, ~df.columns.duplicated(keep="first")].copy()
    return df.reset_index(drop=True)


# Visual brand colors
THEME_COLORS = {
    "primary": "#0f766e",        # Deep teal
    "secondary": "#0284c7",      # Ocean blue
    "accent": "#10b981",         # Emerald green
    "normal": "#16a34a",         # Vibrant green
    "warning": "#eab308",        # Amber yellow
    "critical": "#dc2626",       # Red
    "background": "#f8fafc",     # Light slate
    "card_bg": "#ffffff",        # Clean white
    "text": "#0f172a",           # Dark slate
    "muted": "#64748b"           # Muted gray
}


def apply_plotly_theme(fig: go.Figure, title: Optional[str] = None) -> go.Figure:
    """Apply consistent modern academic styling to Plotly figures."""
    fig.update_layout(
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color="#1e293b"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(
            showgrid=True,
            gridcolor="#f1f5f9",
            linecolor="#cbd5e1",
            tickfont=dict(color="#64748b")
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#f1f5f9",
            linecolor="#cbd5e1",
            tickfont=dict(color="#64748b")
        )
    )
    if title:
        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                font=dict(size=15, color="#0f172a"),
                x=0.01,
                y=0.98
            )
        )
    return fig


def convert_df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to encoded CSV bytes for Streamlit download buttons."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def render_status_pill(status: str) -> str:
    """Render a clean HTML pill badge for Water Quality Monitoring Status."""
    status_upper = status.upper().strip()
    if status_upper == "NORMAL":
        bg, text, dot = "#dcfce7", "#15803d", "🟢"
    elif status_upper == "WARNING":
        bg, text, dot = "#fef9c3", "#a16207", "🟡"
    elif status_upper == "CRITICAL":
        bg, text, dot = "#fee2e2", "#b91c1c", "🔴"
    else:
        bg, text, dot = "#f1f5f9", "#475569", "⚪"

    return (
        f'<span style="background-color: {bg}; color: {text}; font-weight: 600; '
        f'padding: 3px 10px; border-radius: 9999px; font-size: 0.82rem; display: inline-flex; '
        f'align-items: center; gap: 4px;">{dot} {status_upper}</span>'
    )
