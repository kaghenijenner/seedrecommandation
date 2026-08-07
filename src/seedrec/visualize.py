from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESOURCE_ORDER = ["low", "medium", "high", "unknown"]
ZONE_ORDER = [
    "Lake Victoria Crescent and Central Uganda",
    "Eastern and Mt Elgon farming systems",
    "Northern Uganda farming systems",
    "Western and South Western Highlands",
]


def save_generalization_figure(summary: pd.DataFrame, output_path: Path) -> None:
    """Save thesis-ready validation comparisons for balanced accuracy and ROC AUC."""
    required = {"validation", "balanced_accuracy", "roc_auc"}
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"Generalization summary is missing columns: {sorted(missing)}")

    labels = summary["validation"].tolist()
    y = np.arange(len(summary))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.8), dpi=160, sharey=True)
    fig.patch.set_facecolor("white")
    colors = ["#d7b55b", "#4f78a8"]
    fields = ["balanced_accuracy", "roc_auc"]
    titles = ["Balanced accuracy", "ROC AUC"]

    for ax, field, title, color in zip(axes, fields, titles, colors):
        values = summary[field].astype(float).to_numpy()
        bars = ax.barh(y, values, color=color, edgecolor="#29343a", linewidth=0.8, height=0.62)
        ax.axvline(0.5, color="#4a5256", linewidth=1.2, linestyle="--")
        ax.text(0.505, -0.35, "chance reference", color="#4a5256", fontsize=8.5, va="bottom")
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#263238", pad=12)
        ax.grid(axis="x", color="#e6e9e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, colors="#4f5954")
        for bar, value in zip(bars, values):
            ax.text(min(value + 0.015, 0.95), bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("")
    fig.suptitle(
        "Model performance by validation design",
        x=0.08,
        y=0.98,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color="#1f3023",
    )
    fig.text(
        0.08,
        0.93,
        "Selected Random Forest at the frozen deployment threshold; higher is better.",
        ha="left",
        fontsize=10.5,
        color="#59645c",
    )
    fig.text(
        0.08,
        0.025,
        "Source: reports/generalization_summary.csv  •  Synthetic suitability proxy labels; grouped folds have zero group overlap.",
        ha="left",
        fontsize=8.8,
        color="#69736c",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.29, right=0.97, top=0.82, bottom=0.13, wspace=0.16)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_suitability_heatmap(summary: pd.DataFrame, output_path: Path) -> None:
    """Save mean suitability by agro-ecological zone and resource level.

    Each populated cell is annotated with the mean suitability score and the
    number of unique farmer cases behind it. Missing combinations are left
    neutral rather than being treated as zero.
    """
    required = {
        "agro_ecological_zone",
        "resource_level",
        "mean_suitability",
        "cases",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"Heatmap summary is missing columns: {sorted(missing)}")

    zones_present = summary["agro_ecological_zone"].dropna().unique().tolist()
    zones = [zone for zone in ZONE_ORDER if zone in zones_present]
    zones.extend(sorted(set(zones_present).difference(zones)))

    resource_present = summary["resource_level"].dropna().astype(str).unique().tolist()
    resources = [level for level in RESOURCE_ORDER if level in resource_present]
    resources.extend(sorted(set(resource_present).difference(resources)))

    score_matrix = (
        summary.pivot(
            index="agro_ecological_zone",
            columns="resource_level",
            values="mean_suitability",
        )
        .reindex(index=zones, columns=resources)
        .astype(float)
    )
    case_matrix = (
        summary.pivot(
            index="agro_ecological_zone",
            columns="resource_level",
            values="cases",
        )
        .reindex(index=zones, columns=resources)
        .astype(float)
    )

    cmap = LinearSegmentedColormap.from_list(
        "seedrec_olive",
        ["#f5f4e9", "#dfe5bd", "#aeba72", "#66783c"],
    )
    cmap.set_bad("#f2f3ef")

    fig, ax = plt.subplots(figsize=(12.4, 6.8), dpi=160)
    fig.patch.set_facecolor("white")
    masked_scores = np.ma.masked_invalid(score_matrix.to_numpy())
    image = ax.imshow(masked_scores, cmap=cmap, vmin=55, vmax=80, aspect="auto")

    for row_idx in range(len(zones)):
        for col_idx in range(len(resources)):
            score = score_matrix.iloc[row_idx, col_idx]
            cases = case_matrix.iloc[row_idx, col_idx]
            if pd.isna(score):
                label = "—\nno cases"
                color = "#687069"
            else:
                label = f"{score:.1f}\nn={int(cases):,} cases"
                color = "white" if score >= 72 else "#233027"
            ax.text(
                col_idx,
                row_idx,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=10.2,
                fontweight="bold" if not pd.isna(score) else "normal",
                linespacing=1.45,
            )

    ax.set_xticks(range(len(resources)), [level.title() for level in resources])
    ax.set_yticks(
        range(len(zones)),
        [textwrap.fill(zone, width=34) for zone in zones],
    )
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=12)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.set_xlabel("Farmer resource level", labelpad=18, fontsize=10.5, color="#4f5b52")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(resources), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(zones), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.032, pad=0.025)
    colorbar.set_label("Mean suitability score", color="#4f5b52", labelpad=10)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, colors="#4f5b52")

    fig.suptitle(
        "Seed suitability by farming zone and resource level",
        x=0.12,
        y=0.975,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color="#1f3023",
    )
    fig.text(
        0.12,
        0.925,
        "Mean suitability score (0–100); annotations show the number of unique farmer cases.",
        ha="left",
        fontsize=10.5,
        color="#59645c",
    )
    fig.text(
        0.12,
        0.025,
        "Source: reports/group_summary.csv  •  Suitability labels are synthetic pending variety-level field trials.",
        ha="left",
        fontsize=8.8,
        color="#69736c",
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.36, right=0.91, top=0.80, bottom=0.13)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
