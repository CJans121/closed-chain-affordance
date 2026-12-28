#!/usr/bin/env python3
"""Compact paper figures for the randomized IK benchmark (two double-column figures).

  fig_ik_benchmark    2 x 3 small multiples, one column per robot
                        (a) share of queries with a full trajectory vs. IK iteration budget per point
                        (b) iterations per trajectory point vs. number of secondary joints tau
  fig_ik_convergence  1 x 2
                        (a) convergence order: next step size vs. step size (median and 10-90% band)
                        (b) measured vs. predicted linear rate of the projection formulation, rho(G)

Usage:  python3 plot_paper_figures.py --root <main dir> --order-root <validation dir> [--out <dir>]
"""
import argparse
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import plot_benchmark as pb  # noqa: E402  (loaders and the paper theme)

METHODS = pb.METHODS
COLORS = pb.COLORS
LABELS = pb.LABELS
ROBOTS = ["ur5", "spot", "kinova"]
NAMES = pb.ROBOT_NAMES
TAU_SHADES = pb.TAU_BLUES
MUTED = pb.MUTED
DOUBLE = 7.16  # IEEE double-column width, inches

# Same theme as the unified paper (font family, panel, colors, grid); tick labels and legends in regular weight so
# that dense small multiples stay legible.
plt.rcParams.update({
    "font.weight": "normal",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 8,
    "mathtext.default": "regular",
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white", pad_inches=0.03)
    plt.close(fig)


def panel_tag(ax, tag):
    ax.text(-0.02, 1.02, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold")


def method_handles():
    return [Line2D([0], [0], color=COLORS[m], linewidth=2.4) for m in METHODS], [LABELS[m] for m in METHODS]


# ---------------------------------------------------------------------------------------------------------------
# Figure 1: success vs. budget and iterations per point, one column per robot
# ---------------------------------------------------------------------------------------------------------------
def iters_by_tau(points, method):
    out = defaultdict(list)
    for p in points:
        if p["method"] == method and p["converged"] == "1":
            out[int(p["tau"])].append(int(p["iterations"]))
    return out


def fig_ik_benchmark(data, out, default_budget):
    budgets = np.unique(np.round(np.logspace(0, 4, 300)).astype(int))
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.15), sharey="row",
                             gridspec_kw={"hspace": 0.42, "wspace": 0.08, "height_ratios": [1, 1]})
    for c, r in enumerate(ROBOTS):
        by_q = data[r]["by_query"]

        # (a) success vs. budget
        ax = axes[0, c]
        either = 100.0 * sum(any(m[x]["result"] == "FULL" for x in METHODS) for m in by_q.values()) / len(by_q)
        ax.axhline(either, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
        ax.axvline(default_budget, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        for m in METHODS:
            ax.semilogx(budgets, pb.success_curve(by_q, m, budgets), color=COLORS[m], linewidth=2.0,
                        solid_capstyle="round")
        at = {m: pb.success_curve(by_q, m, [default_budget])[0] for m in METHODS}
        for m, dy in zip(METHODS, (-9, 4)):
            ax.annotate(f"{at[m]:.0f}%", (default_budget, at[m]), xytext=(4, dy), textcoords="offset points",
                        fontsize=7.5, color=pb.INK, fontweight="bold")
            ax.plot([default_budget], [at[m]], "o", ms=4, color=COLORS[m], mec="white", mew=0.8, zorder=5)
        ax.set_xlim(1, 1e4)
        ax.set_ylim(0, 100)
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xticklabels(["1", "10", "100", "1k", "10k" if c == 2 else ""])
        ax.minorticks_off()
        ax.set_title(NAMES[r], pad=6)
        if c == 1:
            ax.set_xlabel("Iteration budget per point")
        if c == 0:
            ax.set_ylabel("Full trajectories (%)")
            ax.text(default_budget * 0.88, 3, "default", rotation=90, fontsize=6.5, color=MUTED, ha="right",
                    va="bottom")
            ax.text(1.3, either + 1.5, "either method", fontsize=6.5, color=MUTED, va="bottom")

        # (b) iterations per point vs. tau: median dot, interquartile bar, 5-95% whisker
        ax = axes[1, c]
        for i, m in enumerate(METHODS):
            it = iters_by_tau(data[r]["points"], m)
            for tau in sorted(it):
                v = np.array(it[tau])
                x = tau + (-0.14 if i == 0 else 0.14)
                p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
                ax.plot([x, x], [p5, p95], color=COLORS[m], linewidth=0.9, alpha=0.8, solid_capstyle="butt")
                ax.plot([x, x], [p25, p75], color=COLORS[m], linewidth=5.0, alpha=0.45, solid_capstyle="butt")
                ax.plot([x], [p50], "o", ms=4.5, color=COLORS[m], mec="white", mew=0.8, zorder=5)
                if m == "projection":
                    ax.annotate(f"{p50:.0f}", (x, p50), xytext=(7, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=6.8, color=pb.INK)
                else:
                    ax.annotate(f"{p50:g}", (x, p50), xytext=(6, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=6.8, color=pb.INK)
        ax.set_yscale("log")
        ax.set_ylim(1, 1e4)
        ax.set_xlim(0.5, 4.5)
        ax.set_xticks([1, 2, 3, 4])
        ax.grid(axis="x", visible=False)
        if c == 1:
            ax.set_xlabel(r"Secondary joints $\tau$")
        if c == 0:
            ax.set_ylabel("Iterations per point")

    panel_tag(axes[0, 0], "(a)")
    panel_tag(axes[1, 0], "(b)")
    h, l = method_handles()  # percentile bars in (b) are described in the caption
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.035), frameon=False,
               handlelength=1.8, columnspacing=1.6)
    save(fig, out, "fig_ik_benchmark")


# ---------------------------------------------------------------------------------------------------------------
# Planning time (optional third row): cumulative distribution per robot, same width and style as fig_ik_benchmark
# ---------------------------------------------------------------------------------------------------------------
def fig_ik_time(data, out, warmup=100):
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.05), sharey=True, gridspec_kw={"wspace": 0.08})
    for c, r in enumerate(ROBOTS):
        ax = axes[c]
        by_q = data[r]["by_query"]
        qs = [q for q in pb.full_by_both(by_q) if q >= warmup]  # first queries excluded (cache warm-up)
        for m, dx in zip(METHODS, (1.25, 1.25)):
            t = np.sort([int(by_q[q][m]["planning_time_us"]) / 1000.0 for q in qs])
            y = 100.0 * np.arange(1, len(t) + 1) / len(t)
            ax.semilogx(t, y, color=COLORS[m], linewidth=2.0, solid_capstyle="round")
            med = float(np.median(t))
            ax.plot([med], [50], "o", ms=4.5, color=COLORS[m], mec="white", mew=0.8, zorder=5)
            ax.annotate(f"{med:.3f} ms" if med < 1 else f"{med:.2f} ms", (med, 50), xytext=(6, -2),
                        textcoords="offset points", ha="left", va="top", fontsize=7.5, fontweight="bold",
                        color=pb.INK)
        ax.set_xlim(0.05, 2e3)
        ax.set_ylim(0, 100)
        ax.set_xticks([0.1, 1, 10, 100, 1000])
        ax.set_xticklabels(["0.1", "1", "10", "100", "1k"])
        ax.minorticks_off()
        ax.set_title(f"{NAMES[r]} (n = {len(qs)})", pad=6)
        if c == 1:
            ax.set_xlabel("Planning time per trajectory (ms)")
        if c == 0:
            ax.set_ylabel("Trajectories (%)")
    h, l = method_handles()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.09), frameon=False, handlelength=1.8,
               columnspacing=1.6)
    save(fig, out, "fig_ik_time")


# ---------------------------------------------------------------------------------------------------------------
# Figure 2: convergence order and rate validation
# ---------------------------------------------------------------------------------------------------------------
def step_pairs(order_rows, robots, method, floor=1e-13):
    xs, ys = [], []
    for r in robots:
        for (meth, _q, _k), c in pb.step_curves(order_rows[r]).items():
            if meth != method:
                continue
            s = np.array([v for _, v, _ in c])
            s = s[s > 0]
            if len(s) < 2:
                continue
            a, b = s[:-1], s[1:]
            keep = (a > floor) & (b > floor)
            xs.append(a[keep])
            ys.append(b[keep])
    return np.concatenate(xs), np.concatenate(ys)


def order_estimate(order_rows, robots, method, cap=0.2):
    """Median of q = log(s3/s2) / log(s2/s1) over consecutive uncapped steps (same estimator as plot_benchmark)."""
    est = []
    for r in robots:
        for (meth, _q, _k), c in pb.step_curves(order_rows[r]).items():
            if meth != method:
                continue
            s = [v for _, v, _ in c]
            for a, b, d in zip(s, s[1:], s[2:]):
                if 0 < a < cap * 0.995 and b > 1e-13 and d > 1e-14 and b < a and abs(math.log(b / a)) > 1e-3:
                    est.append(math.log(d / b) / math.log(b / a))
    return float(np.median(est))


def fig_ik_convergence(order_rows, order_points, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.75), gridspec_kw={"wspace": 0.32})

    # (a) order: binned median and 10-90% band of the next step size
    edges = np.logspace(-10, 0, 31)
    orders = {}
    curves = {}
    for m in METHODS:
        x, y = step_pairs(order_rows, ROBOTS, m)
        orders[m] = order_estimate(order_rows, ROBOTS, m)
        cx, med, lo, hi = [], [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (x >= a) & (x < b)
            if k.sum() < 100:  # drop sparse bins (round-off floor near convergence)
                continue
            cx.append(math.sqrt(a * b))
            lo_, med_, hi_ = np.percentile(y[k], [10, 50, 90])
            med.append(med_), lo.append(lo_), hi.append(hi_)
        ax1.fill_between(cx, lo, hi, color=COLORS[m], alpha=0.22, linewidth=0)
        ax1.loglog(cx, med, color=COLORS[m], linewidth=2.0, marker="o", ms=3, mec="white", mew=0.6)
        curves[m] = (np.array(cx), np.array(med))
    # Measured order (slope on log-log axes) written next to each curve
    for m, (frac, dx, dy) in {"projection": (0.45, -6, 8), "loop_closure": (0.45, 8, -8)}.items():
        cx, cy = curves[m]
        i = int(frac * (len(cx) - 1))
        ax1.annotate(f"slope {orders[m]:.2f}", (cx[i], cy[i]), xytext=(dx, dy), textcoords="offset points",
                     ha="right" if dx < 0 else "left", va="center", fontsize=7.5, fontweight="bold",
                     color=COLORS[m])
    ax1.set_xlim(1e-10, 1)
    ax1.set_ylim(1e-15, 1)
    ax1.set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax1.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax1.minorticks_off()
    ax1.set_xlabel(r"Step size $\|\Delta\theta_p^{(i)}\|$ (rad)")
    ax1.set_ylabel(r"Next step size $\|\Delta\theta_p^{(i+1)}\|$ (rad)")
    ax1.set_title("Convergence order", pad=6)
    h = [Line2D([0], [0], color=COLORS[m], linewidth=2.0) for m in METHODS]
    ax1.legend(h, [LABELS[m] for m in METHODS], loc="lower right",
               handlelength=1.6)
    panel_tag(ax1, "(a)")

    # (b) rate validation, colored by tau
    pairs = pb.rate_pairs(order_rows, order_points, ROBOTS)
    pred, meas, tau = pairs[:, 0], pairs[:, 1], pairs[:, 2].astype(int)
    lo = 0.4
    ax2.plot([lo, 1], [lo, 1], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    for t in (1, 2, 3, 4):
        k = tau == t
        ax2.scatter(pred[k], meas[k], s=7, color=TAU_SHADES[t], alpha=0.75, linewidths=0, label=f"$\\tau$ = {t}",
                    zorder=2 + t)
    corr = np.corrcoef(pred, meas)[0, 1]
    med = np.median(np.abs(pred - meas))
    ax2.text(0.04, 0.96, "correlation {:.4f}\nmedian absolute difference\n${} \\times 10^{{{}}}$".format(corr, *f"{med:.1e}".split("e")[0:1], int(f"{med:.1e}".split("e")[1])),
             transform=ax2.transAxes, va="top", fontsize=7.5, color=pb.INK, linespacing=1.4)
    ax2.set_xlim(lo, 1)
    ax2.set_ylim(lo, 1)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"Predicted rate $\varrho(\mathbf{G})$")
    ax2.set_ylabel("Measured rate")
    ax2.set_title("Projection rate", pad=6)
    ax2.legend(loc="lower right", markerscale=2.2, handletextpad=0.3, borderpad=0.5)
    panel_tag(ax2, "(b)")
    save(fig, out, "fig_ik_convergence")
    return orders, corr, med, len(pred)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--order-root", required=True)
    p.add_argument("--out", default="figures")
    p.add_argument("--default-budget", type=int, default=200)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = pb.load_main(a.root, ROBOTS)
    order_rows = {r: pb.read(os.path.join(a.order_root, r, "bench_iters.csv")) for r in ROBOTS}
    order_points = {r: pb.read(os.path.join(a.order_root, r, "bench_points.csv")) for r in ROBOTS}
    fig_ik_benchmark(data, a.out, a.default_budget)
    fig_ik_time(data, a.out)
    orders, corr, med, n = fig_ik_convergence(order_rows, order_points, a.out)
    print(f"order: projection {orders['projection']:.2f}, loop closure {orders['loop_closure']:.2f}; "
          f"rate validation n = {n}, corr {corr:.4f}, median |error| {med:.1e}")


if __name__ == "__main__":
    main()
