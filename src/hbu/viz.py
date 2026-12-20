"""Shared matplotlib figures (evaluation, training, UI) with one consistent style.

Colors follow a validated reference palette: categorical hues in a fixed order
(color follows the activity, never its rank), a single-hue sequential blue ramp
for magnitudes, recessive grid/axes, text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#b4b4b4"
UNCLEAR_GREY = "#dcdcdc"  # "cannot tell": lighter than idle, never a series hue

# Fixed activity -> slot mapping so every figure colors an activity the same way.
ACTIVITY_ORDER = ["pouring", "adding_ingredient", "stirring", "drinking", "picking_up_object", "placing_object", "idle"]


def activity_color(label: str) -> str:
    if label == "idle":
        return NEUTRAL
    if label == "unclear":
        return UNCLEAR_GREY
    if label in ACTIVITY_ORDER:
        return CATEGORICAL[ACTIVITY_ORDER.index(label)]
    return CATEGORICAL[7]


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def _save(fig: plt.Figure, path: Path | None) -> plt.Figure:
    fig.tight_layout()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
    return fig


def confusion_figure(cm: np.ndarray, labels: list[str], title: str, path: Path | None = None) -> plt.Figure:
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(norm, cmap=LinearSegmentedColormap.from_list("seq", ["#ffffff", *SEQ_BLUE]), vmin=0, vmax=1)
    ticks = [lbl.replace("_", " ") for lbl in labels]
    ax.set_xticks(range(len(labels)), ticks, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), ticks)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if norm[i, j] > 0.55 else INK,
                )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9, loc="left")
    _style(ax)
    return _save(fig, path)


def bar_figure(
    names: list[str],
    values: list[float],
    title: str,
    xlabel: str,
    path: Path | None = None,
    fmt: str = "{:.3f}",
    xlim: tuple[float, float] | None = None,
) -> plt.Figure:
    """Horizontal single-series bars (one color; the title names the measure)."""
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, values, height=0.6, color=CATEGORICAL[0], edgecolor="white", linewidth=2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    for yi, v in zip(y, values, strict=False):
        ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9, loc="left")
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    return _save(fig, path)


def timeline_figure(
    tracks: dict[str, list[dict[str, Any]]],
    fps: float,
    title: str,
    path: Path | None = None,
    markers: list[dict[str, Any]] | None = None,
) -> plt.Figure:
    """Activity timelines: one row per track (e.g. ground truth / predicted), segments colored by activity."""
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(tracks) + 1.9))
    seen: list[str] = []
    for row, (_name, events) in enumerate(tracks.items()):
        for e in events:
            s, t = e["start_frame"] / fps, (e["end_frame"] + 1) / fps
            lbl = e["activity_label"]
            ax.barh(row, t - s, left=s, height=0.6, color=activity_color(lbl), edgecolor="white", linewidth=1.5)
            if lbl not in seen:
                seen.append(lbl)
    for m in markers or []:
        ax.axvline(m["t"], color=INK_2, linewidth=0.8, linestyle=":")
        # labels sit in a reserved strip inside the axes, above the first row, clear of the title
        ax.text(
            m["t"],
            -0.62,
            m["label"].replace("_", " "),
            fontsize=7,
            color=INK_2,
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.set_yticks(range(len(tracks)), list(tracks))
    ax.set_ylim(len(tracks) - 0.5, -0.85 if markers else -0.5)  # inverted: first row on top
    ax.set_xlabel("time (s)")
    ax.set_title(title, fontsize=9, loc="left")
    order = [a for a in ACTIVITY_ORDER if a in seen] + [a for a in seen if a not in ACTIVITY_ORDER]
    handles = [plt.Rectangle((0, 0), 1, 1, color=activity_color(a)) for a in order]
    ax.legend(
        handles,
        [a.replace("_", " ") for a in order],
        ncol=4,
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
    )
    _style(ax)
    return _save(fig, path)


def latency_figure(stages: dict[str, float], title: str, path: Path | None = None) -> plt.Figure:
    names = list(stages)
    return bar_figure(names, [stages[n] for n in names], title, "mean latency per frame (ms)", path, "{:.1f}")
