"""Figures of the trading-date fraction experiment (protocol Section 6 step 8, Section 7).

One figure per metric, 2 x 2 panels with a shared y axis. Top row, what beside when: (a) Q1
crossover inputs, (b) Q4 random versus crossover dates. Bottom row: (c) Q2 restricting an
existing policy, (d) Q3 training dates, crossover versus random. Only pooled rows of ``tdf_summary.csv`` are
plotted (point estimate and 95% interval); no statistic is computed here.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

FAMILIES = [("moving_average", "Moving average", "#257de0", "o"),
            ("bollinger", "Bollinger", "#f47230", "s")]
CURVE = [("at_f10", 10), ("at_f20", 20), ("at_f40", 40), ("at_f60", 60), ("at_f80", 80), ("at_daily", 100)]
YLABELS = {"Return%": "Difference in return (pp)",
           "Sharpe": "Difference in Sharpe ratio",
           "MaxDD%": "Difference in max drawdown\n(pp; + = smaller)",
           "trades": "Difference in trades",
           "invested_fraction": "Difference in invested\nfraction (pp)"}
FILE_STEMS = {"Return%": "tdf_main_return", "Sharpe": "tdf_supp_sharpe", "MaxDD%": "tdf_supp_maxdd",
              "trades": "tdf_supp_trades", "invested_fraction": "tdf_supp_invested"}
ZERO = "#9c9c9c"
INK = "#2b2b2b"
FIGSIZE = (7.2, 4.9)
CROSSOVER_X = 124            # categorical position of the crossover-dates point in panel (d)
DIVIDER_X = 112
DODGE = 1.4                  # offset in x units (% of trading dates)


def _row(summary, question, metric, family, contrast, statistic):
    sel = summary[(summary["scope"] == "pooled") & (summary["question"] == question)
                  & (summary["metric"] == metric) & (summary["family"] == family)
                  & (summary["contrast"] == contrast) & (summary["statistic"] == statistic)]
    if len(sel) != 1:
        raise ValueError(f"Expected one pooled row for {(question, metric, family, contrast, statistic)}, got {len(sel)}")
    return sel.iloc[0]


class _Recorder:
    """Collects every drawn value together with the key of the summary row it came from."""

    def __init__(self):
        self.rows = []

    def add(self, panel, key, x, y, lo, hi):
        self.rows.append(dict(panel=panel, question=key[0], metric=key[1], family=key[2], contrast=key[3],
                              statistic=key[4], x=x, estimate=y, ci_low=lo, ci_high=hi))


def _draw_series(ax, rec, panel, xs, rows, keys, color, marker, filled, dashed, offset, connect, zorder=3):
    ys = np.array([r["estimate"] for r in rows], float)
    lo = np.array([r["ci_low"] for r in rows], float)
    hi = np.array([r["ci_high"] for r in rows], float)
    xp = np.asarray(xs, float) + offset
    for x, y, a, b, k in zip(xp, ys, lo, hi, keys):
        rec.add(panel, k, x, y, a, b)
    if connect:
        ax.plot(xp, ys, color=color, lw=1.2, ls="--" if dashed else "-", zorder=zorder - 1, solid_capstyle="round")
    ax.errorbar(xp, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=color, elinewidth=0.8, capsize=0, zorder=zorder)
    ax.plot(xp, ys, ls="none", marker=marker, ms=4.5, mfc=color if filled else "white", mec=color, mew=1.0, zorder=zorder + 1)


def _curve(summary, metric, question, contrast, family):
    keys = [(question, metric, family, contrast, stat) for stat, _ in CURVE]
    return [_row(summary, *k) for k in keys], keys


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(INK)
    ax.axhline(0, color=ZERO, lw=0.8, zorder=1)
    ax.tick_params(axis="both", labelsize=6.5, length=2.5, width=0.6, pad=2)


def plot_tdf_figure(summary, metric, path_stem=None):
    """Draw the four-panel figure for ``metric``; save ``{path_stem}.png`` (dpi 300) and ``.pdf``; return the figure.

    The values drawn are kept in ``fig.tdf_records`` and are asserted against ``summary`` before saving.
    """
    if metric not in YLABELS:
        raise ValueError(f"Unknown metric {metric!r}")
    rec = _Recorder()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, grid = plt.subplots(2, 2, figsize=FIGSIZE, sharey=True)
        axes = [grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1]]
        for ax in axes:
            _style(ax)
        xs = [x for _, x in CURVE]

        # (a) Q1
        ax = axes[0]
        for i, (fam, _, col, mk) in enumerate(FAMILIES):
            rows, keys = _curve(summary, metric, "Q1", "DC-DI", fam)
            _draw_series(ax, rec, "a", xs, rows, keys, col, mk, True, False, (i - 0.5) * 2 * DODGE, True)

        # (b) Q4
        ax = axes[1]
        for i, (fam, _, col, mk) in enumerate(FAMILIES):
            keys = [("Q4", metric, fam, c, "estimate") for c in ("DI@obs-DI@crossover", "DC@obs-DC@crossover")]
            _draw_series(ax, rec, "b", [0, 1], [_row(summary, *k) for k in keys], keys, col, mk, True, False,
                         (i - 0.5) * 0.24, False)
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1], ["Indicators", "Indicators &\ncrossovers"])
        ax.set_xlabel("Input representation of the policy", fontsize=6.5)
        ax.tick_params(axis="x", labelsize=6.5)

        # (c) Q2: policy by fill, family by colour and shape
        ax = axes[2]
        series = [("DI", False, True), ("DC", True, False)]
        for i, (fam, _, col, mk) in enumerate(FAMILIES):
            for j, (pol, filled, dashed) in enumerate(series):
                rows, keys = _curve(summary, metric, "Q2", f"{pol}@f-{pol}@daily", fam)
                _draw_series(ax, rec, "c", xs, rows, keys, col, mk, filled, dashed, (2 * i + j - 1.5) * DODGE * 1.3, True)

        # (d) Q3: curve plus the crossover-dates point
        ax = axes[3]
        for i, (fam, _, col, mk) in enumerate(FAMILIES):
            off = (i - 0.5) * 2 * DODGE
            rows, keys = _curve(summary, metric, "Q3", "EC-RC", fam)
            _draw_series(ax, rec, "d", xs, rows, keys, col, mk, True, False, off, True)
            k = ("Q3", metric, fam, "EC-RC", "crossover_point")
            _draw_series(ax, rec, "d", [CROSSOVER_X], [_row(summary, *k)], [k], col, mk, True, False, off, False)
        ax.axvline(DIVIDER_X, color=ZERO, lw=0.5, zorder=1)

        for ax in (axes[0], axes[2], axes[3]):
            ticks = [x for x in xs]
            labels = [str(x) for x in xs]
            if ax is axes[3]:
                ticks.append(CROSSOVER_X)
                labels.append("crossover\ndates")
            ax.set_xticks(ticks, labels)
            ax.set_xlim(0, CROSSOVER_X + 15 if ax is axes[3] else 109)
            ax.set_xlabel("Trading dates (% of daily)", fontsize=6.5)
        for ax in (axes[0], axes[2], axes[3]):
            ax.tick_params(axis="x", labelsize=6.5)
        for ax in (axes[0], axes[2]):
            ax.set_ylabel(YLABELS[metric], fontsize=6.5, labelpad=3)
        axes[1].tick_params(axis="y", labelleft=True)
        axes[3].tick_params(axis="y", labelleft=True)

        titles = ["(a) What: crossover inputs", "(b) When: random vs crossover dates",
                  "(c) Restricting an existing policy", "(d) Training dates: crossover vs random"]
        for ax, t in zip(axes, titles):
            ax.set_title(t, loc="left", fontsize=7, fontweight="bold", pad=4, linespacing=1.1)

        # shared y range from the plotted intervals (shared axis, same unit in every panel)
        r = pd.DataFrame(rec.rows)
        lo, hi = min(0.0, r.ci_low.min()), max(0.0, r.ci_high.max())
        pad = 0.06 * (hi - lo if hi > lo else 1.0)
        axes[0].set_ylim(lo - pad, hi + pad)

        handles = [Line2D([], [], color=c, marker=m, ms=4.5, lw=1.2, label=n) for _, n, c, m in FAMILIES]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
                   fontsize=7, handlelength=2.0, columnspacing=2.0, handletextpad=0.5)
        policy = [Line2D([], [], color="#555555", marker="o", ms=4.5, lw=1.2, ls="-", label="Indicators & crossovers"),
                  Line2D([], [], color="#555555", marker="o", ms=4.5, lw=1.2, ls="--", mfc="white", label="Indicators")]
        axes[2].legend(handles=policy, title="Policy inputs", title_fontsize=6, loc="lower right", frameon=False,
                       fontsize=6, handlelength=2.0, handletextpad=0.5)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.11, wspace=0.12, hspace=0.42)

        records = pd.DataFrame(rec.rows)
        check_against_summary(summary, records)
        fig.tdf_records = records
        if path_stem is not None:
            path_stem = Path(path_stem)
            path_stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(f"{path_stem}.png", dpi=300, facecolor="white")
            fig.savefig(f"{path_stem}.pdf", facecolor="white")
    return fig


def check_against_summary(summary, records):
    """Assert every drawn value equals the pooled summary row it came from (merge on the row key)."""
    keys = ["question", "metric", "family", "contrast", "statistic"]
    pooled = summary[summary["scope"] == "pooled"][keys + ["estimate", "ci_low", "ci_high"]]
    merged = records.merge(pooled, on=keys, how="left", suffixes=("", "_summary"), validate="many_to_one")
    for c in ("estimate", "ci_low", "ci_high"):
        if merged[c + "_summary"].isna().any() or not np.allclose(merged[c], merged[c + "_summary"], rtol=0, atol=1e-12):
            raise AssertionError(f"Plotted {c} differs from the summary row")
    return merged


def plot_all(summary, out_dir):
    """Render the main figure and the four supplementary figures; return {metric: figure}."""
    out_dir = Path(out_dir)
    return {m: plot_tdf_figure(summary, m, out_dir / stem) for m, stem in FILE_STEMS.items()}
