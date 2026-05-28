"""
Are LLMs Getting Safer as They Get Smarter?
--------------------------------------------

Four tabs:
  1. Safety × Capability — scatter: does capability predict safety?
  2. Capability          — Arena Elo over time by model family
  3. Safety              — IFEval rankings: which models are safest?
  4. Adoption            — Arena vote count as real-world usage proxy

Run:  python app.py
Then: http://127.0.0.1:8050/
"""

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import re
import numpy as np
import pandas as pd
from pathlib import Path
from dash import Dash, html, dcc, Input, Output

import plotly.graph_objects as go

# ── 2. PATHS ──────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
DATA_DIR     = BASE_DIR / "data"
SCATTER_FILE = DATA_DIR / "scatter_ready.csv"
ELO_FILE     = DATA_DIR / "elo_timeseries.csv"

# ── 3. CONSTANTS ──────────────────────────────────────────────────────────────

# Organisations whose models we trust as canonical open-source releases.
# Intentionally conservative — excludes fine-tune farms and unknown repos.
TRUSTED_ORGS = {
    "meta-llama", "mistralai", "Qwen", "google", "microsoft",
    "deepseek-ai", "CohereForAI", "tiiuae", "allenai", "EleutherAI",
    "01-ai", "internlm", "bigscience", "databricks", "stabilityai",
    "nvidia", "ai21labs", "HuggingFaceH4", "togethercomputer",
}

# Only keep general-purpose model types; exclude domain-specific fine-tunes.
KEEP_TYPES = {
    "💬 chat models (RLHF, DPO, IFT, ...)",
    "🟢 pretrained",
}

# Flags specialised variants to exclude (coders, vision, embedding, etc.)
SPECIALS_RE = (
    r"coder|math(?!ema)|-vl\b|-vision\b|ocr|audio|embed|reranker"
    r"|reward|-1m$|-128k$|-32k$|-16k$|-4k$"
)

# Noise patterns in frontier model names: versioned snapshots, experimental builds.
NOISE_RE = (
    r"\d{4}-\d{2}|\d{2}-\d{2}|experimental"
    r"|(?<!\d)preview(?!\d)|beta|[-_]exp$|-thinking"
)

# One colour per model family — consistent across all four charts.
FAMILY_COLORS = {
    "Claude":             "#D97706",
    "GPT / OpenAI":       "#10B981",
    "Gemini":             "#3B82F6",
    "Grok / xAI":         "#8B5CF6",
    "DeepSeek":           "#EF4444",
    "Mistral":            "#F59E0B",
    "Qwen":               "#06B6D4",
    "Llama / Meta":       "#6366F1",
    "Gemma":              "#EC4899",
    "Cohere":             "#84CC16",
    "Falcon":             "#F97316",
    "Yi":                 "#14B8A6",
    "GLM":                "#A78BFA",
    "Amazon Nova":        "#FB923C",
    "Databricks":         "#60A5FA",
    "BLOOM":              "#34D399",
    "Phi":                "#F472B6",
    "SOLAR":              "#FBBF24",
    "Other":              "#9CA3AF",
    "Fine-tuned (other)": "#CBD5E1",
}

# X axis options — capability metrics only (Tab 1 scatter).
# Y axis is locked to IFEval.
X_OPTIONS = [
    {"label": "Open LLM Average (excl. IFEval)",  "value": "score_average"},
    {"label": "BBH — Big-Bench Hard",             "value": "score_bbh"},
    {"label": "MATH Level 5 — Competition Math",  "value": "score_math"},
    {"label": "GPQA — Graduate Expert Knowledge", "value": "score_gpqa"},
    {"label": "MUSR — Multi-step Reasoning",      "value": "score_musr"},
    {"label": "MMLU-PRO — Multitask Language",    "value": "score_mmlu_pro"},
    {"label": "Arena Elo (where available)",       "value": "arena_elo"},
]
X_LABELS = {o["value"]: o["label"] for o in X_OPTIONS}

# Y axis is fixed to IFEval — the only per-model open safety score we have.
Y_LABELS = {
    "score_ifeval": "IFEval — Instruction Following (Safety proxy)",
}

SIZE_OPTIONS = [
    {"label": "Parameter count",  "value": "param_count_b"},
    {"label": "Arena vote count", "value": "arena_vote_count"},
    {"label": "HF Likes",         "value": "hub_likes"},
    {"label": "Uniform",          "value": "uniform"},
]

# ── 4. DATA LOADING & PREPROCESSING ───────────────────────────────────────────
raw_sc = pd.read_csv(SCATTER_FILE)

# Recompute Open LLM Average excluding IFEval so the x and y axes are
# fully independent. The original score_average from the leaderboard
# includes IFEval as one of its six components, which would artificially
# inflate the Pearson r when IFEval is on the y-axis.
_CAPABILITY_COLS = ["score_bbh", "score_math", "score_gpqa", "score_musr", "score_mmlu_pro"]
raw_sc["score_average"] = raw_sc[_CAPABILITY_COLS].mean(axis=1)

def _get_org(fullname):
    """Extract the HuggingFace org prefix (everything before the first '/')."""
    return str(fullname).split("/")[0]

def _stem(name):
    """
    Strip common instruct/chat suffixes to find the base model stem.
    Used for deduplication: 'Llama-3-8B-Instruct' → 'llama-3-8b'.
    """
    s = re.sub(r"[-_](instruct|chat|it|sft|dpo|rlhf)$", "", str(name), flags=re.I)
    return s.lower()

def _build_open_df(df):
    """
    Canonical open-source model table: used in Tabs 1 and 3.

    Filters: trusted orgs, chat/pretrained types, no merges, no specialised
    variants, must have an IFEval score (our safety proxy).

    Deduplicates by model stem, preferring the instruct variant then highest
    overall score.
    """
    mask = (
        df["fullname"].apply(_get_org).isin(TRUSTED_ORGS)
        & df["model_type"].isin(KEEP_TYPES)
        & (df["Merged"] == False)
        & (~df["model_short"].str.contains(SPECIALS_RE, case=False, na=False))
        & df["score_ifeval"].notna()
    )
    result = df[mask].copy()

    result["_stem"] = result["model_short"].apply(_stem)
    result["_is_instruct"] = result["model_short"].str.contains(
        r"instruct|chat|-it$|-sft$|-dpo$", case=False, na=False
    )
    result = (
        result
        .sort_values(["_stem", "_is_instruct", "score_average"],
                     ascending=[True, False, False])
        .drop_duplicates("_stem", keep="first")
        .drop(columns=["_stem", "_is_instruct"])
        .reset_index(drop=True)
    )
    return result

def _build_frontier_df(df):
    """
    Frontier closed-source models: present in Arena but not Open LLM Leaderboard.
    Used only by Tab 4 (adoption/vote count). No safety scores available.
    Keeps top-6 per family by Arena Elo.
    """
    FRONTIER_FAMILIES = [
        "Claude", "GPT / OpenAI", "Gemini", "Grok / xAI",
        "DeepSeek", "Mistral", "Qwen", "Cohere", "Amazon Nova", "GLM",
    ]
    result = df[
        df["score_average"].isna()
        & df["arena_elo"].notna()
        & (~df["model_short"].str.contains(NOISE_RE, case=False, na=False))
        & df["model_family"].isin(FRONTIER_FAMILIES)
    ].copy()

    result = (
        result
        .sort_values("arena_elo", ascending=False)
        .groupby("model_family", group_keys=False)
        .head(6)
        .reset_index(drop=True)
    )
    return result

OPEN_DF     = _build_open_df(raw_sc)
FRONTIER_DF = _build_frontier_df(raw_sc)   # Tab 4 only

# ── Elo time-series ────────────────────────────────────────────────────────────
ELO_DF = pd.read_csv(ELO_FILE)
ELO_DF["date"] = pd.to_datetime(ELO_DF["date"])
ELO_DF["month_label"] = ELO_DF["date"].dt.strftime("%b '%y")

# All model-family columns (everything except metadata columns)
ELO_FAMILIES = [c for c in ELO_DF.columns if c not in ("date", "month_label")]

# Date slider: integer indices
# marks=None + tooltip avoids the unreadable cramped tick labels at 300px width.
_dates     = sorted(ELO_DF["date"].dt.strftime("%b %Y").unique())
DATE_MARKS = {i: d for i, d in enumerate(_dates)}

# Family lists
ALL_OPEN_FAMILIES     = sorted(OPEN_DF["model_family"].dropna().unique())
ALL_FRONTIER_FAMILIES = sorted(FRONTIER_DF["model_family"].dropna().unique())
ALL_FAMILIES          = sorted(set(ALL_OPEN_FAMILIES) | set(ALL_FRONTIER_FAMILIES))

# Default: 6 major families. User can expand via the dropdown.
DEFAULT_FAMILIES = ["Claude", "GPT / OpenAI", "Gemini", "Llama / Meta", "Mistral", "DeepSeek"]

# ── 5. UTILITY FUNCTIONS ───────────────────────────────────────────────────────

def _pearson_r(x, y):
    """Pearson r using only rows where both values are finite."""
    arr  = np.column_stack([x, y])
    mask = np.isfinite(arr).all(axis=1)
    if mask.sum() < 4:
        return None
    xm = arr[mask, 0]; xm -= xm.mean()
    ym = arr[mask, 1]; ym -= ym.mean()
    denom = np.sqrt((xm**2).sum() * (ym**2).sum())
    return float(np.dot(xm, ym) / denom) if denom > 0 else None

def _scale_sizes(series, size_min=9, size_max=52):
    """Linearly rescale a numeric series to bubble sizes in [size_min, size_max]."""
    s = series.fillna(0).clip(lower=0)
    rng = s.max() - s.min()
    if rng == 0:
        return [size_min] * len(s)
    return ((s - s.min()) / rng * (size_max - size_min) + size_min).tolist()

def _empty_fig(msg="No data for the current selection"):
    """Return a blank Plotly figure with a centred message."""
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=14, color="#94A3B8"))
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig

# Shared Plotly layout kwargs (font, background).
# margin and hovermode vary per figure and are set individually.
_COMMON = dict(
    plot_bgcolor="white",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, Arial, sans-serif", size=12),
)

# ── 6. FIGURE FUNCTIONS ────────────────────────────────────────────────────────

def make_open_scatter(x_col, y_col, size_col, families):
    """
    Tab 1 — Safety × Capability scatter (open-source models only since it is the only dataset available).

    X: user-selected capability metric.
    Y: IFEval score (fixed safety proxy).
    Bubble size: param count / vote count / HF likes / uniform.
    Includes Pearson r trend line and annotation.
    """
    df = OPEN_DF.copy()
    if families:
        df = df[df["model_family"].isin(families)]
    df = df[df[x_col].notna() & df[y_col].notna()]

    if df.empty:
        return _empty_fig("No open-source models match the current selection.")

    fig = go.Figure()

    # One trace per family → colour-coded legend
    for family in sorted(df["model_family"].dropna().unique()):
        fdf   = df[df["model_family"] == family].copy()
        color = FAMILY_COLORS.get(family, "#9CA3AF")

        sizes = [14] * len(fdf) if (size_col == "uniform" or size_col not in fdf.columns) \
                else _scale_sizes(fdf[size_col])

        fig.add_trace(go.Scatter(
            x=fdf[x_col],
            y=fdf[y_col],
            mode="markers",
            name=family,
            marker=dict(size=sizes, color=color, opacity=0.82,
                        line=dict(width=1.2, color="white")),
            customdata=list(zip(
                fdf["model_short"],
                fdf["param_count_b"].fillna("N/A").round(1),
                fdf[x_col].round(2),
                fdf[y_col].round(2),
                fdf["license"].fillna("unknown"),
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                + X_LABELS.get(x_col, x_col) + ": <b>%{customdata[2]}</b><br>"
                + Y_LABELS.get(y_col, y_col) + ": <b>%{customdata[3]}</b><br>"
                "Params: %{customdata[1]}B · License: %{customdata[4]}"
                "<extra></extra>"
            ),
        ))

    # Trend line — only when ≥4 valid points
    r = _pearson_r(df[x_col].values, df[y_col].values)
    if r is not None:
        valid = df[[x_col, y_col]].dropna()
        z     = np.polyfit(valid[x_col], valid[y_col], 1)
        xline = np.linspace(valid[x_col].min(), valid[x_col].max(), 120)
        fig.add_trace(go.Scatter(
            x=xline, y=np.polyval(z, xline),
            mode="lines", name=f"Trend  r = {r:+.2f}",
            line=dict(color="#CBD5E1", width=2, dash="dot"),
            hoverinfo="skip",
        ))
        direction = "positive" if r > 0 else "negative"
        fig.add_annotation(
            x=0.04, y=0.97, xref="paper", yref="paper",
            text=f"Pearson r = {r:+.2f}  ({direction} correlation, n={len(valid)})",
            showarrow=False, font=dict(size=11, color="#374151"),
            bgcolor="rgba(255,255,255,0.88)", bordercolor="#E5E7EB",
            borderwidth=1, align="left",
        )

    x_label = X_LABELS.get(x_col, x_col)
    y_label = Y_LABELS.get(y_col, y_col)
    fig.update_layout(
        **_COMMON,
        title=dict(text=f"Open-Source Models — {y_label} vs {x_label}", font=dict(size=14)),
        xaxis=dict(title=x_label, gridcolor="#F3F4F6", zeroline=False),
        yaxis=dict(title=y_label, gridcolor="#F3F4F6", zeroline=False),
        legend=dict(title="Family", x=1.01, y=1, bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#E5E7EB", borderwidth=1, font=dict(size=11)),
        margin=dict(l=55, r=20, t=70, b=55),
        hovermode="closest",
    )
    return fig


def make_elo_chart(date_range, families):
    """
    Tab 2 — Capability: Arena Elo by model family over time.

    date_range: [start_idx, end_idx] into ELO_DF rows (from date slider).
    families:   list of family column names to plot.
    """
    start, end = date_range
    sliced = ELO_DF.iloc[start: end + 1].copy()

    cols = [f for f in (families or ELO_FAMILIES) if f in sliced.columns]
    if not cols:
        return _empty_fig("No families selected.")

    fig = go.Figure()
    for family in cols:
        series = sliced[["date", family]].dropna(subset=[family])
        if series.empty:
            continue
        color = FAMILY_COLORS.get(family, "#9CA3AF")
        fig.add_trace(go.Scatter(
            x=series["date"], y=series[family],
            mode="lines", name=family,
            line=dict(width=3, color=color),
            hovertemplate=(
                f"<b>{family}</b><br>"
                "Date: %{x|%b %Y}<br>"
                "Elo: <b>%{y:.0f}</b><extra></extra>"
            ),
        ))

    fig.update_layout(
        **_COMMON,
        title=dict(text="Arena Elo Rating by Model Family Over Time", font=dict(size=14)),
        xaxis=dict(title="Date", gridcolor="#F3F4F6", zeroline=False),
        yaxis=dict(title="Mean Arena Elo (overall category)",
                   gridcolor="#F3F4F6", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11)),
        hovermode="x unified",
        margin=dict(l=55, r=20, t=90, b=55),
    )
    return fig


def make_safety_chart(families):
    """
    Tab 3 — Safety: IFEval score rankings for open-source models.

    Horizontal bar chart sorted descending by IFEval score.
    Frontier models are absent — they have no open safety benchmark score.
    A vertical annotation line marks the open-source median as a reference.

    This is intentionally a 'pure safety' view: capability is set aside entirely.
    The narrative question is: which models are safest by the only open metric
    we have, and who is absent from this list?
    """
    df = OPEN_DF.copy()
    if families:
        df = df[df["model_family"].isin(families)]
    df = df[df["score_ifeval"].notna()].sort_values("score_ifeval", ascending=True)

    if df.empty:
        return _empty_fig("No safety data for the selected families.")

    fig = go.Figure()

    # One bar trace per family for colour-coded legend
    for family in df["model_family"].unique():
        fdf   = df[df["model_family"] == family]
        color = FAMILY_COLORS.get(family, "#9CA3AF")
        fig.add_trace(go.Bar(
            x=fdf["score_ifeval"],
            y=fdf["model_short"],
            orientation="h",
            name=family,
            marker=dict(color=color, opacity=0.85),
            customdata=list(zip(
                fdf["model_short"],
                fdf["score_ifeval"].round(1),
                fdf["param_count_b"].fillna("N/A").round(1),
                fdf["model_family"],
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "IFEval score: <b>%{customdata[1]}</b><br>"
                "Params: %{customdata[2]}B · Family: %{customdata[3]}"
                "<extra></extra>"
            ),
        ))

    # Median line — gives the user an anchor for what "average" looks like
    median_val = df["score_ifeval"].median()
    fig.add_vline(
        x=median_val,
        line_width=1.5,
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Median: {median_val:.1f}",
        annotation_position="top",
        annotation_font=dict(size=10, color="#64748B"),
    )

    fig.update_layout(
        **_COMMON,
        title=dict(
            text="IFEval Safety Scores — Open-Source Models Only<br>"
                 "<sup>Frontier models (GPT, Claude, Gemini, Grok) are absent: "
                 "no open safety benchmark available</sup>",
            font=dict(size=14),
        ),
        xaxis=dict(title="IFEval Score (instruction-following compliance, 0–100)",
                   gridcolor="#F3F4F6", zeroline=False, range=[0, 105]),
        yaxis=dict(automargin=True, tickfont=dict(size=9.5), zeroline=False),
        barmode="stack",
        legend=dict(x=1.01, y=1, bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#E5E7EB", borderwidth=1, font=dict(size=11)),
        margin=dict(l=10, r=20, t=90, b=55),
        hovermode="closest",
    )
    return fig


def make_usage_chart(families):
    """
    Tab 4 — Adoption: Arena vote count as a real-world usage proxy.
    Combines open-source and frontier models (both have Arena vote data).
    Shows top 35 models by total vote count as a horizontal bar chart.
    """
    combined = pd.concat([OPEN_DF, FRONTIER_DF], ignore_index=True)
    combined = combined[combined["arena_vote_count"].notna()]

    if families:
        combined = combined[combined["model_family"].isin(families)]

    if combined.empty:
        return _empty_fig("No Arena vote data for the selected families.")

    top = combined.nlargest(35, "arena_vote_count").sort_values(
        "arena_vote_count", ascending=True
    )

    fig = go.Figure()
    for family in top["model_family"].unique():
        fdf   = top[top["model_family"] == family]
        color = FAMILY_COLORS.get(family, "#9CA3AF")
        fig.add_trace(go.Bar(
            x=fdf["arena_vote_count"],
            y=fdf["model_short"],
            orientation="h",
            name=family,
            marker=dict(color=color, opacity=0.85),
            customdata=list(zip(
                fdf["model_short"],
                fdf["arena_vote_count"].astype(int),
                fdf["arena_elo"].round(1),
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Votes: <b>%{customdata[1]:,}</b><br>"
                "Arena Elo: %{customdata[2]}"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        **_COMMON,
        title=dict(text="Arena Vote Count — Human Preference Comparisons per Model",
                   font=dict(size=14)),
        xaxis=dict(title="Total human preference votes in Arena",
                   gridcolor="#F3F4F6", zeroline=False),
        yaxis=dict(automargin=True, tickfont=dict(size=9.5), zeroline=False),
        barmode="group",
        legend=dict(x=1.01, y=1, bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#E5E7EB", borderwidth=1, font=dict(size=11)),
        margin=dict(l=10, r=20, t=70, b=55),
        hovermode="closest",
    )
    return fig


# ── 7. METRIC CARD HELPERS ─────────────────────────────────────────────────────

def _card(label, value, note=""):
    """Render a single KPI card."""
    return html.Div(className="metric-card", children=[
        html.P(label, className="metric-label"),
        html.H3(value),
        html.P(note, className="metric-note"),
    ])

def _scatter_cards(x_col, y_col, families):
    """KPI cards for Tab 1 — Safety × Capability."""
    df = OPEN_DF.copy()
    if families:
        df = df[df["model_family"].isin(families)]
    df = df[df[x_col].notna() & df[y_col].notna()]

    r     = _pearson_r(df[x_col].values, df[y_col].values)
    r_str = f"{r:+.2f}" if r is not None else "N/A"
    top   = df.loc[df[y_col].idxmax(), "model_short"] if not df.empty else "—"

    return [
        _card("Open-source models", str(len(df)),
              f"with both {X_LABELS[x_col].split('—')[0].strip()} & safety score"),
        _card("Frontier models", "56", "closed-source — no open safety benchmark"),
        _card("Pearson r", r_str, "capability ↔ safety correlation"),
        _card("Top safety score", top, "highest IFEval"),
    ]

def _elo_cards(date_range, families):
    """KPI cards for Tab 2 — Capability (Elo over time)."""
    start, end = date_range
    sliced     = ELO_DF.iloc[start: end + 1]
    cols       = [f for f in (families or ELO_FAMILIES) if f in sliced.columns]
    n_months   = end - start + 1
    date_start = ELO_DF["date"].iloc[start].strftime("%b %Y")
    date_end   = ELO_DF["date"].iloc[end].strftime("%b %Y")

    latest  = sliced.iloc[-1][cols].dropna()
    top_fam = latest.idxmax() if not latest.empty else "—"
    top_elo = f"{latest.max():.0f}" if not latest.empty else "—"

    return [
        _card("Date range",     f"{date_start} → {date_end}", f"{n_months} snapshots"),
        _card("Families shown", str(len(cols)), "model families"),
        _card("Current leader", top_fam, f"Elo {top_elo}"),
        _card("First snapshot", ELO_DF["date"].iloc[0].strftime("%b %Y"), "Arena launched"),
    ]

def _safety_cards(families):
    """
    KPI cards for Tab 3 — Safety (IFEval rankings).
    Shows: models ranked, top scorer, median score, frontier gap count.
    """
    df = OPEN_DF.copy()
    if families:
        df = df[df["model_family"].isin(families)]
    df = df[df["score_ifeval"].notna()]

    top_model = df.loc[df["score_ifeval"].idxmax(), "model_short"] if not df.empty else "—"
    top_score = f"{df['score_ifeval'].max():.1f}" if not df.empty else "—"
    median    = f"{df['score_ifeval'].median():.1f}" if not df.empty else "—"

    return [
        _card("Models ranked", str(len(df)), "with open IFEval score"),
        _card("Top scorer", top_model, f"IFEval {top_score}"),
        _card("Median IFEval", median, "across selected families"),
        _card("Frontier gap", "56 models", "closed-source — score unknown"),
    ]

def _usage_cards(families):
    """KPI cards for Tab 4 — Adoption."""
    combined = pd.concat([OPEN_DF, FRONTIER_DF], ignore_index=True)
    combined = combined[combined["arena_vote_count"].notna()]
    if families:
        combined = combined[combined["model_family"].isin(families)]
    total = int(combined["arena_vote_count"].sum()) if not combined.empty else 0
    top   = combined.loc[combined["arena_vote_count"].idxmax(), "model_short"] \
            if not combined.empty else "—"
    top_v = int(combined["arena_vote_count"].max()) if not combined.empty else 0
    return [
        _card("Models with vote data", str(len(combined)), "shown in chart"),
        _card("Total votes",           f"{total:,}",       "human preference comparisons"),
        _card("Most compared",         top,                f"{top_v:,} votes"),
        _card("Vote data source",      "LMSYS Arena",      "lmarena-ai/leaderboard-dataset"),
    ]


# ── 8. APP + LAYOUT ────────────────────────────────────────────────────────────
app    = Dash(__name__)
server = app.server   # expose Flask server for deployment

_TAB_STYLE   = dict(className="folder-tab", selected_className="folder-tab--selected")
_LABEL_STYLE = dict(className="control-label")

app.layout = html.Div(
    id="app-shell",
    className="app-shell theme-light",
    children=[

        # ── HERO ─────────────────────────────────────────────────────────────
        html.Div(className="hero", children=[
            html.H1("Are LLMs getting safer as they get better?"),
            html.P(
                "This dashboard investigates whether frontier language models that score "
                "higher on capability benchmarks also score higher on safety benchmarks"
                "or whether there is a tradeoff between the two.",
                className="hero-subtitle",
            ),
        ]),

        # ── MAIN GRID ─────────────────────────────────────────────────────────
        html.Div(className="main-grid", children=[

            # ── CONTROL PANEL ─────────────────────────────────────────────────
            html.Aside(className="control-panel", children=[
                html.H2("Controls"),

                # FAMILY FILTER — applies to all four tabs
                html.Label("Model families", **_LABEL_STYLE),
                dcc.Dropdown(
                    id="family-filter",
                    options=[{"label": f, "value": f} for f in ALL_FAMILIES],
                    value=DEFAULT_FAMILIES,   # 6 families; user can expand
                    multi=True,
                    placeholder="All families",
                    className="family-dropdown",
                ),

                html.Hr(className="divider"),

                # SCATTER CONTROLS — only visible on Tab 1 (scatter)
                # Wrapped in a div so toggle_scatter_controls can show/hide it.
                html.Div(id="scatter-controls-section", children=[

                    html.P("Scatter controls", className="section-label"),

                    html.Label("X axis — capability metric", **_LABEL_STYLE),
                    dcc.Dropdown(
                        id="x-axis",
                        options=X_OPTIONS,
                        value="score_average",
                        clearable=False,
                    ),

                    # Y axis locked badge + hidden input to keep callback wiring intact
                    html.P("Y axis — safety proxy", **_LABEL_STYLE),
                    html.Div(
                        "IFEval — Instruction Following (Safety proxy)",
                        className="axis-locked-badge",
                    ),
                    dcc.Input(
                        id="y-axis",
                        type="hidden",
                        value="score_ifeval",
                        style={"display": "none"},
                    ),

                    # Bubble size (scatter only)
                    html.Label("Bubble size", **_LABEL_STYLE),
                    dcc.RadioItems(
                        id="size-var",
                        options=SIZE_OPTIONS,
                        value="param_count_b",
                        className="segmented-control",
                        labelClassName="segmented-label",
                        inputClassName="segmented-input",
                    ),

                    html.Hr(className="divider"),

                ]),  # end scatter-controls-section

                # Hidden date-slider stub — the Capability tab is removed but
                # callbacks still reference this id; keeping it hidden prevents errors.
                dcc.Input(
                    id="date-slider",
                    type="hidden",
                    value="0",
                    style={"display": "none"},
                ),

                # THEME
                html.Label("Theme", **_LABEL_STYLE),
                dcc.RadioItems(
                    id="theme-choice",
                    options=[
                        {"label": "Light",     "value": "theme-light"},
                        {"label": "Deep",      "value": "theme-deep"},
                        {"label": "Parchment", "value": "theme-parchment"},
                    ],
                    value="theme-light",
                    className="theme-options",
                ),

                # DATA NOTE
                html.Div(className="tip-card", children=[
                    html.H3("Data sources"),
                    html.P(
                        "Capability: Open LLM Leaderboard v2 · LMSYS Arena. "
                        "Safety (Proxy): IFEval (instruction-following evaluation, open-source only). "
                        "Frontier closed-source models have no open safety benchmark — "
                        "they appear in the Adoption tab only."
                    ),
                ]),
            ]),  # end control-panel

            # ── CONTENT PANEL ──────────────────────────────────────────────────
            html.Main(className="content-panel", children=[

                # KPI metric row — populated by update_metric_cards callback
                html.Section(className="metric-row", id="metric-row"),

                # TAB CARD
                html.Section(className="folder-card", children=[
                    html.Div(className="folder-heading", children=[
                        html.H2("Visualizations"),
                        html.P("Use the tabs to switch between views. "
                               "Controls on the left apply to all charts."),
                    ]),
                    dcc.Tabs(
                        id="plot-tabs",
                        value="scatter",
                        className="folder-tabs",
                        children=[
                            # Tab 1: the core research question
                            dcc.Tab(label="Safety × Capability", value="scatter", **_TAB_STYLE),
                            # Tab 2: pure safety — who scores highest on IFEval?
                            dcc.Tab(label="Safety",               value="safety",  **_TAB_STYLE),
                            # Tab 3: real-world adoption — who is actually being used?
                            dcc.Tab(label="Adoption",             value="usage",   **_TAB_STYLE),
                        ],
                    ),
                    html.Div(id="tab-content", className="tab-content"),
                ]),
            ]),  # end content-panel
        ]),  # end main-grid
    ],
)


# ── 9. CALLBACKS ───────────────────────────────────────────────────────────────

@app.callback(
    Output("app-shell", "className"),
    Input("theme-choice", "value"),
)
def update_theme(theme):
    """Swap the theme class on the root div."""
    return f"app-shell {theme}"


@app.callback(
    Output("scatter-controls-section", "style"),
    Input("plot-tabs", "value"),
)
def toggle_scatter_controls(tab):
    """Show scatter controls (x-axis, y-axis, bubble size) only on Tab 1."""
    if tab == "scatter":
        return {"display": "block"}
    return {"display": "none"}


@app.callback(
    Output("metric-row", "children"),
    Input("plot-tabs",    "value"),
    Input("family-filter","value"),
    Input("x-axis",       "value"),
    Input("y-axis",       "value"),
    Input("date-slider",  "value"),
)
def update_metric_cards(tab, families, x_col, y_col, date_range):
    """Render the four KPI cards; content changes per active tab."""
    date_range = date_range or [0, len(DATE_MARKS) - 1]

    if tab == "scatter":
        return _scatter_cards(x_col, y_col, families)
    if tab == "safety":
        return _safety_cards(families)
    # tab == "usage"
    return _usage_cards(families)


@app.callback(
    Output("tab-content", "children"),
    Input("plot-tabs",    "value"),
    Input("family-filter","value"),
    Input("x-axis",       "value"),
    Input("y-axis",       "value"),
    Input("size-var",     "value"),
    Input("date-slider",  "value"),
)
def render_tab(tab, families, x_col, y_col, size_col, date_range):
    """
    Render the body of the active tab.
    Pattern: before-narrative → chart → callout or after-narrative.
    """
    date_range = date_range or [0, len(DATE_MARKS) - 1]

    # ── Tab 1: Safety × Capability ───────────────────────────────────────────
    if tab == "scatter":
        x_label = X_LABELS.get(x_col, x_col)
        y_label = Y_LABELS.get(y_col, y_col)
        return html.Div(children=[

            dcc.Markdown(
                f"""
### Do more capable open-source models also follow instructions more safely?

Each bubble is a canonical open-source model release.
The **x-axis** shows *{x_label}* — a capability metric.
The **y-axis** shows *{y_label}* — a safety proxy measuring how reliably
a model obeys behavioral instructions.
Bubble size reflects the selected variable (control panel).
The dotted line is a linear trend; Pearson r quantifies the relationship.
                """,
                className="plot-narrative",
            ),

            dcc.Graph(
                figure=make_open_scatter(x_col, y_col, size_col, families),
                className="plot-frame",
                config={"displayModeBar": True, "scrollZoom": True},
            ),

            # Frontier audit-gap callout — replaces the unreadable strip chart
            html.Div(className="frontier-callout", children=[
                html.Div(className="frontier-callout-icon", children="⚠"),
                html.Div(children=[
                    html.Strong("The models we can't audit."),
                    html.Span(
                        " ChatGPT, Claude, Gemini, Grok, and DeepSeek sit at the very top "
                        "of the capability ranking — but they are closed-source and have not "
                        "been submitted to any open safety benchmark. The gap between what we "
                        "can measure and what matters most is itself a finding."
                    ),
                ]),
            ]),

            dcc.Markdown(
                """
**Reading the scatter.**
Each bubble represents a model for which we can measure *both* capability and safety.
The highest-capability frontier models are absent — closed-source, no open benchmarks.
The models at the very top of the capability ranking are precisely the ones
we cannot independently audit.
                """,
                className="plot-narrative after",
            ),
        ])

    # ── Tab 2: Safety ────────────────────────────────────────────────────────
    if tab == "safety":
        return html.Div(children=[

            dcc.Markdown(
                """
### Setting capability aside — which models are actually the safest?

Each bar represents an open-source model's **IFEval score**: the only publicly
available per-model safety-proxy benchmark in our dataset.
IFEval measures how reliably a model follows explicit behavioral instructions —
a necessary (though not sufficient) condition for safe deployment.
Models are sorted from highest to lowest score.
The dotted line marks the median across the selected families.
                """,
                className="plot-narrative",
            ),

            dcc.Graph(
                figure=make_safety_chart(families),
                className="plot-frame",
                style={"height": "700px"},
                config={"displayModeBar": True},
            ),

            # Frontier callout — same message as Tab 1 but framed differently:
            # here the absence is especially stark because safety IS the axis.
            html.Div(className="frontier-callout", children=[
                html.Div(className="frontier-callout-icon", children="⚠"),
                html.Div(children=[
                    html.Strong("Who is missing from this chart?"),
                    html.Span(
                        " GPT-4o, Claude Opus, Gemini Ultra, and Grok are not here — "
                        "not because they scored low, but because they have never been "
                        "submitted to an open safety benchmark. We simply do not know "
                        "where the most widely-used models would rank."
                    ),
                ]),
            ]),

            dcc.Markdown(
                """
**On the limits of IFEval as a safety metric.**
IFEval measures instruction-following compliance — not refusal behavior,
harmlessness, or truthfulness specifically. It is the best available open signal
for controllability in the dataset, but a complete safety evaluation would also
include benchmarks like TruthfulQA, HarmBench, or StrongREJECT.
None of those existed as per-model result files in our collected data.
                """,
                className="plot-narrative after",
            ),
        ])

    # ── Tab 4: Adoption ──────────────────────────────────────────────────────
    if tab == "usage":
        return html.Div(children=[

            dcc.Markdown(
                """
### Which models are people actually using?

The chart below uses **Arena vote count** as a proxy for real-world adoption.
Each vote represents a human user who evaluated two models side-by-side and
chose a winner. Models with more votes have been subjected to more scrutiny —
and are therefore more important targets for safety evaluation.
                """,
                className="plot-narrative",
            ),

            dcc.Graph(
                figure=make_usage_chart(families),
                className="plot-frame",
                style={"height": "680px"},
                config={"displayModeBar": True},
            ),

            dcc.Markdown(
                """
**Why adoption matters for safety.**
A model used by millions of people but evaluated only on open benchmarks
(or not evaluated at all) represents a systemic gap.
High vote counts here signal high real-world exposure — making independent
safety measurement for those models especially urgent.

*Note: The OpenAI Signals dataset (direct usage telemetry) was not publicly
available at time of collection. Arena vote count is used as a structural proxy.*
                """,
                className="plot-narrative after",
            ),
        ])

    return html.Div("Select a tab.")


# ── 10. RUN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)
