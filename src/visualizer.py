"""Visualisations for the Sprints employer partner analytics engagement.

Two static figures for the report and two interactive Plotly products for the
employer partners. Colour choices come from the ColorBrewer colourblind safe
palette that Seaborn ships as "colorblind", and the static figures use the
object oriented Axes interface with a style sheet applied once at import.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from matplotlib.colors import to_hex

PALETTE = sns.color_palette("colorblind")
TRACK_COLOURS = {
    "Advanced Data Analysis": PALETTE[0],
    "AI & Machine Learning": PALETTE[2],
    "Full Stack Web Development": PALETTE[3],
}

TRACK_COLOUR_HEX = {name: to_hex(colour) for name, colour in TRACK_COLOURS.items()}

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "font.size": 10,
})


def static_score_panel(df: pd.DataFrame, path: str | Path, column: str = "skill_mastery_index") -> Path:
    """One publication figure built from two different chart types.

    Left panel: the distribution of the Skill Mastery Index by track.
    Right panel: the same index as a boxplot by track, which shows the median
    and the spread that a histogram hides. Both use the object oriented Axes
    interface and the same colour per track.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    tracks = list(TRACK_COLOURS)

    for track in tracks:
        values = df.loc[df["track_name"] == track, column].dropna()
        left.hist(values, bins=30, alpha=0.55, label=track, color=TRACK_COLOURS[track])
    left.set_title("Overall score by track")
    left.set_xlabel("Overall module score (0 to 100)")
    left.set_ylabel("Learners")
    left.legend(frameon=False, fontsize=8, loc="upper left")

    data = [df.loc[df["track_name"] == track, column].dropna() for track in tracks]
    box = right.boxplot(data, tick_labels=[t.replace(" ", "\n") for t in tracks], patch_artist=True,
                        widths=0.55, showfliers=False, medianprops={"color": "#1a1a1a", "linewidth": 1.4})
    for patch, track in zip(box["boxes"], tracks):
        patch.set_facecolor(TRACK_COLOURS[track])
        patch.set_alpha(0.75)
        patch.set_edgecolor("#333333")
    right.set_title("Spread of the index within each track")
    right.set_ylabel("Overall module score")
    right.grid(axis="x", visible=False)

    fig.suptitle("How mastery is distributed across the 2023 talent pipeline", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path)
    plt.close(fig)
    return path


def correlation_heatmap(df: pd.DataFrame, path: str | Path) -> Path:
    """Annotated correlation heatmap of early modules against the capstone."""
    columns = ["module_1_score", "module_2_score", "module_3_score",
               "module_4_score", "module_5_score", "module_6_score",
               "module_7_score", "module_8_score", "module_9_score",
               "module_10_score", "capstone_score", "engagement_score"]
    labels = ["Module 1", "Module 2", "Module 3", "Module 4", "Module 5", "Module 6",
              "Module 7", "Module 8", "Module 9", "Module 10", "Capstone", "Engagement"]
    corr = df[columns].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 7.5},
                cmap="vlag", center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, cbar_kws={"label": "Pearson correlation", "shrink": 0.8}, ax=ax)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels, rotation=0)
    ax.set_title("Early module performance against final capstone score")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path)
    plt.close(fig)
    return path


def pipeline_dashboard(df: pd.DataFrame, best: pd.DataFrame, path: str | Path) -> Path:
    """Interactive four panel dashboard of the talent pipeline.

    Panels: mastery distribution by track, engagement against mastery, median
    mastery by cohort, and the share of learners clearing an employer threshold.
    Hover tooltips on every mark, and a range slider on the mastery axis so a
    partner can zoom into the part of the distribution they care about.
    """
    tracks = list(TRACK_COLOURS)
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Skill Mastery Index by track", "Engagement against mastery",
                        "Median mastery by cohort", "Learners clearing an employer threshold"),
        vertical_spacing=0.24, horizontal_spacing=0.19,
    )

    for track in tracks:
        subset = df[df["track_name"] == track]
        fig.add_trace(go.Histogram(
            x=subset["skill_mastery_index"], name=track, opacity=0.62, nbinsx=40,
            marker_color=TRACK_COLOUR_HEX[track],
            hovertemplate="%{y} learners<br>Index %{x:.0f}<extra>" + track + "</extra>",
        ), row=1, col=1)

    for track in tracks:
        subset = df[df["track_name"] == track]
        fig.add_trace(go.Scatter(
            x=subset["engagement_score"], y=subset["skill_mastery_index"], mode="markers",
            name=track, marker=dict(size=4, opacity=0.45, color=TRACK_COLOUR_HEX[track]),
            customdata=subset[["learner_id", "cohort_id"]],
            hovertemplate="%{customdata[0]} (%{customdata[1]})<br>Engagement %{x:.0f}<br>Index %{y:.1f}<extra></extra>",
            showlegend=False,
        ), row=1, col=2)

    cohort_medians = df.groupby("cohort_id")["skill_mastery_index"].median().sort_values()
    fig.add_trace(go.Bar(
        x=cohort_medians.values, y=cohort_medians.index, orientation="h",
        marker_color="#4c72b0", name="Median mastery",
        hovertemplate="%{y}<br>Median index %{x:.1f}<extra></extra>", showlegend=False,
    ), row=2, col=1)

    threshold_counts = (
        best.groupby("track_name")["clears_threshold"].mean().mul(100).round(1).sort_values()
    )
    fig.add_trace(go.Bar(
        x=threshold_counts.values, y=threshold_counts.index, orientation="h",
        marker_color=[TRACK_COLOUR_HEX[t] for t in threshold_counts.index], name="Share clearing",
        hovertemplate="%{y}<br>%{x:.1f} percent clear their best role's threshold<extra></extra>",
        showlegend=False,
    ), row=2, col=2)

    fig.update_xaxes(title_text="Skill Mastery Index", row=1, col=1,
                     rangeslider=dict(visible=True, thickness=0.06))
    fig.update_xaxes(title_text="Engagement score", row=1, col=2)
    fig.update_xaxes(title_text="Median index", row=2, col=1)
    fig.update_xaxes(title_text="Percent of learners", row=2, col=2)
    fig.update_layout(
        height=880, width=1180, bargap=0.08,
        title="Sprints 2023 talent pipeline: a partner's view",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=60, r=30, t=100, b=50), plot_bgcolor="white",
    )
    path = Path(path)
    fig.write_html(path, include_plotlyjs=True)
    return path


def animated_progression(monthly: pd.DataFrame, path: str | Path) -> Path:
    """Animated scatter of engagement and assessment scores across the program.

    Each frame is a program month. The x axis is the average engagement of the
    learners who were still being assessed that month and the y axis is the
    average module score, so the trace moves as cohorts thin out and the
    remaining learners pull the averages up.
    """
    frames = monthly.copy()
    frames["program_month"] = frames["program_month"].astype(int)
    fig = px.scatter(
        frames, x="avg_engagement", y="avg_score", animation_frame="program_month",
        animation_group="track_name", color="track_name", size="learners_with_data",
        size_max=42, range_x=[frames["avg_engagement"].min() - 5, frames["avg_engagement"].max() + 5],
        range_y=[frames["avg_score"].min() - 5, frames["avg_score"].max() + 5],
        color_discrete_map=TRACK_COLOUR_HEX,
        labels={"avg_engagement": "Average engagement score", "avg_score": "Average module score",
                "program_month": "Program month", "track_name": "Track", "learners_with_data": "Learners"},
        hover_data={"learners_with_data": True},
        title="Assessment scores and engagement across the 12 month program",
    )
    fig.update_traces(marker=dict(line=dict(width=1, color="white")))
    fig.update_layout(height=620, width=1000, plot_bgcolor="white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    path = Path(path)
    fig.write_html(path, include_plotlyjs=True)
    return path


def save_all(df: pd.DataFrame, best: pd.DataFrame, monthly: pd.DataFrame, assets_dir: str | Path) -> dict:
    """Build every visual asset and return the paths."""
    assets = Path(assets_dir)
    assets.mkdir(parents=True, exist_ok=True)
    return {
        "static_panel": static_score_panel(df, assets / "fig_static_score_panel.png"),
        "heatmap": correlation_heatmap(df, assets / "fig_correlation_heatmap.png"),
        "dashboard": pipeline_dashboard(df, best, assets / "talent_dashboard.html"),
        "animation": animated_progression(monthly, assets / "progression_animation.html"),
    }
