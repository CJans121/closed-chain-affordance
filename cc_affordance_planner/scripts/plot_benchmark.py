#!/usr/bin/env python3
"""Paper figures and table for the randomized IK benchmark (cc_affordance_planner_benchmark).

Inputs (one sub-directory per robot: ur5/, spot/, kinova/):
  --root        main run (default closure thresholds): bench_queries.csv, bench_points.csv
  --order-root  validation run (tight closure thresholds, full histories): bench_points.csv, bench_iters.csv

Outputs in --out (each panel is its own PDF + PNG, sized for an IEEE single column, to be placed with subfigure):
  Main paper
    fig_success_vs_budget    share of queries with a full trajectory vs. IK iteration budget (all robots)
    fig_convergence_order    next step size vs. step size: slope 1 = linear, slope 2 = quadratic
    fig_rate_validation      measured vs. predicted (Appendix D) linear rate of the projection formulation
    table_ik_benchmark.tex   success at the default budget, iterations per point by tau, planning time
  Supplementary
    supp_success_vs_budget_<robot>, supp_iters_by_tau_<robot>, supp_planning_time_<robot>

Usage:  python3 plot_benchmark.py --root <main dir> --order-root <validation dir> [--out <dir>]
                                  [--robots ur5 spot kinova] [--history 100] [--default-budget 200]
"""
import argparse
import csv
import math
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
# Theme: matches the figures of the unified planning paper (bold DejaVu Sans, light panel, tab10-style colors)
# ---------------------------------------------------------------------------------------------------------------
METHODS = ["projection", "loop_closure"]
LABELS = {"projection": "Projection", "loop_closure": "Loop closure"}
COLORS = {"projection": "#4a90c1", "loop_closure": "#fc963d"}
TAU_BLUES = {1: "#a9cbe6", 2: "#6fa8d6", 3: "#3b7fb9", 4: "#1d4f7c"}  # projection-blue family, light to dark
ROBOT_NAMES = {"ur5": "UR5", "spot": "Spot arm", "kinova": "Kinova Gen3"}
ROBOT_STYLES = {"ur5": "-", "spot": "--", "kinova": ":"}
PANEL = "#f8f9fa"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRIDC = "#dfe2e6"
SINGLE = (3.5, 2.75)  # IEEE single-column panel, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.facecolor": PANEL,
    "axes.edgecolor": "#3a3a3a",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRIDC,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": "#3a3a3a",
    "ytick.color": "#3a3a3a",
    "text.color": INK,
    "axes.labelcolor": INK,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#cfd3d8",
    "legend.fancybox": False,
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "bf",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def method_legend(ax, loc, extra=None, **kw):
    handles = [Line2D([0], [0], color=COLORS[m], linewidth=2.5) for m in METHODS]
    labels = [LABELS[m] for m in METHODS]
    if extra:
        handles += extra[0]
        labels += extra[1]
    ax.legend(handles, labels, loc=loc, **kw)


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------
def load_main(root, robots):
    data = {}
    for r in robots:
        by_q = defaultdict(dict)
        for row in read(os.path.join(root, r, "bench_queries.csv")):
            by_q[int(row["query"])][row["method"]] = row
        by_q = {q: m for q, m in by_q.items() if len(m) == 2}
        data[r] = {"by_query": by_q, "points": read(os.path.join(root, r, "bench_points.csv"))}
    return data


def full_by_both(by_q):
    return [q for q, m in by_q.items() if all(m[x]["result"] == "FULL" for x in METHODS)]


def step_curves(rows):
    curves = defaultdict(list)
    for h in rows:
        if int(h["iteration"]) >= 1:  # iteration 0 is the starting guess (no step)
            curves[(h["method"], int(h["query"]), int(h["point"]))].append(
                (int(h["iteration"]), float(h["step_norm"]), float(h["theta_s_err"])))
    return {k: sorted(c) for k, c in curves.items()}


def success_curve(by_q, method, budgets):
    need = [int(m[method]["max_point_iters"]) if m[method]["result"] == "FULL" else math.inf for m in by_q.values()]
    n = len(need)
    return np.array([100.0 * sum(v <= b for v in need) / n for b in budgets])


# ---------------------------------------------------------------------------------------------------------------
# Main-paper figures
# ---------------------------------------------------------------------------------------------------------------
def fig_success_vs_budget(data, robots, out, default_budget):
    budgets = np.unique(np.round(np.logspace(0, 4, 240)).astype(int))
    fig, ax = plt.subplots(figsize=SINGLE)
    for r in robots:
        for m in METHODS:
            ax.semilogx(budgets, success_curve(data[r]["by_query"], m, budgets), color=COLORS[m],
                        linestyle=ROBOT_STYLES[r], linewidth=2.2)
    ax.axvline(default_budget, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(default_budget * 1.12, 91.5, "default budget", fontsize=7, color=MUTED, va="bottom")
    ax.set_xlim(1, budgets[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("IK Iteration Budget per Point")
    ax.set_ylabel("Full Trajectories (%)")
    ax.set_title("Success Rate vs. IK Budget")
    robot_handles = [Line2D([0], [0], color=MUTED, linestyle=ROBOT_STYLES[r], linewidth=1.8) for r in robots]
    method_legend(ax, "lower right", extra=(robot_handles, [ROBOT_NAMES[r] for r in robots]))
    save(fig, out, "fig_success_vs_budget")


def fig_convergence_order(order_rows, robots, out, cap=0.2, per_method=6000):
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=SINGLE)
    estimates = {}
    for m in METHODS:
        pairs, orders = [], []
        for r in robots:
            for (meth, _, _), c in step_curves(order_rows[r]).items():
                if meth != m:
                    continue
                s = [v for _, v, _ in c]
                pairs += [(a, b) for a, b in zip(s, s[1:]) if 0 < a < cap * 0.995 and b > 0]
                for a, b, d in zip(s, s[1:], s[2:]):
                    if 0 < a < cap * 0.995 and b > 1e-13 and d > 1e-14 and b < a and abs(math.log(b / a)) > 1e-3:
                        orders.append(math.log(d / b) / math.log(b / a))
        pairs = np.array(pairs)
        if len(pairs) > per_method:
            pairs = pairs[rng.choice(len(pairs), per_method, replace=False)]
        estimates[m] = statistics.median(orders)
        ax.loglog(pairs[:, 0], pairs[:, 1], "o", markersize=2.2, markeredgewidth=0, alpha=0.35, color=COLORS[m])
    x = np.logspace(-10, 0, 20)
    ax.loglog(x, x, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.loglog(x, x ** 2, color=MUTED, linewidth=1.0, linestyle=(0, (1, 2)))
    ax.text(3e-9, 1e-8, "slope 1", rotation=33, fontsize=7, color=MUTED)
    ax.text(6e-7, 2e-12, "slope 2", rotation=52, fontsize=7, color=MUTED)
    ax.set_xlim(1e-9, 1)
    ax.set_ylim(1e-14, 1)
    ax.set_xlabel(r"Step Size $\|\Delta\theta_p^{(i)}\|$")
    ax.set_ylabel(r"Next Step Size $\|\Delta\theta_p^{(i+1)}\|$")
    ax.set_title("Convergence Order")
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=6, color=COLORS[m]) for m in METHODS]
    ax.legend(handles, [f"{LABELS[m]} ($\\hat{{q}}$ = {estimates[m]:.2f})" for m in METHODS], loc="upper left")
    save(fig, out, "fig_convergence_order")
    return estimates


def rate_pairs(order_rows, order_points, robots):
    """(predicted, measured, tau) for every converged projection solve with enough iterations."""
    out = []
    for r in robots:
        pred = {}
        for p in order_points[r]:
            if p["method"] == "projection" and p.get("predicted_rate") not in (None, "", "nan"):
                pred[(int(p["query"]), int(p["point"]))] = (float(p["predicted_rate"]), int(p["tau"]))
        for (meth, q, k), c in step_curves(order_rows[r]).items():
            if meth != "projection" or (q, k) not in pred:
                continue
            e = np.array([v for _, _, v in c])
            e = e[e > 0]
            if len(e) < 8:
                continue
            ratios = e[1:] / e[:-1]
            measured = float(np.median(ratios[len(ratios) // 2:]))  # asymptotic half of the solve
            out.append((pred[(q, k)][0], measured, pred[(q, k)][1]))
    return np.array(out)


def fig_rate_validation(pairs, out):
    fig, ax = plt.subplots(figsize=SINGLE)
    for t in (1, 2, 3, 4):
        sel = pairs[pairs[:, 2] == t]
        ax.plot(sel[:, 0], sel[:, 1], "o", markersize=2.6, markeredgewidth=0, alpha=0.6, color=TAU_BLUES[t],
                label=f"$\\tau$ = {t}")
    lo = max(0.0, math.floor(min(pairs[:, 0].min(), pairs[:, 1].min()) * 10) / 10)
    ax.plot([lo, 1], [lo, 1], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    corr = np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]
    med = float(np.median(np.abs(pairs[:, 1] - pairs[:, 0])))
    ax.text(0.97, 0.05, f"n = {len(pairs):,}\ncorrelation = {corr:.4f}\nmedian |error| = {med:.0e}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor="#cfd3d8"))
    ax.set_xlim(lo, 1)
    ax.set_ylim(lo, 1)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Predicted Rate $\varrho(\mathbf{G})$")
    ax.set_ylabel("Measured Rate")
    ax.set_title("Projection Rate: Theory vs. Data")
    ax.legend(loc="upper left", markerscale=2.2, handletextpad=0.2)
    save(fig, out, "fig_rate_validation")
    return corr, med


def table_tex(data, robots, out, default_budget, history):
    lines = [
        "% Generated by plot_benchmark.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Randomized IK benchmark (1{,}000 queries per robot, both formulations on identical queries).}",
        "\\label{tab:ik_benchmark}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        " & & Success at & \\multicolumn{2}{c}{Iterations / point} & Planning \\\\",
        "\\cmidrule(lr){4-5}",
        "Robot & Formulation & budget " + str(default_budget) + " & $\\tau{=}1$ & $\\tau{=}4$ & time (ms) \\\\",
        "\\midrule",
    ]
    for r in robots:
        by_q = data[r]["by_query"]
        both = full_by_both(by_q)
        pts = defaultdict(dict)
        for p in data[r]["points"]:
            pts[(int(p["query"]), int(p["point"]))][p["method"]] = p
        for i, m in enumerate(METHODS):
            succ = success_curve(by_q, m, [default_budget])[0]
            its = {}
            for t in (1, 4):
                v = [int(d[m]["iterations"]) for d in pts.values()
                     if len(d) == 2 and all(d[x]["converged"] == "1" for x in METHODS) and int(d[m]["tau"]) == t]
                its[t] = statistics.median(v)
            tm = statistics.median(int(by_q[q][m]["planning_time_us"]) for q in both if q >= history) / 1000
            name = ROBOT_NAMES[r] if i == 0 else ""
            tfmt = f"{tm:.3f}" if tm < 1 else f"{tm:.2f}"
            lines.append(f"{name} & {LABELS[m]} & {succ:.0f}\\% & {its[1]:.0f} & {its[4]:.0f} & {tfmt} \\\\")
        if r != robots[-1]:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    with open(os.path.join(out, "table_ik_benchmark.tex"), "w") as f:
        f.write("\n".join(lines))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------
# Supplementary figures (per robot)
# ---------------------------------------------------------------------------------------------------------------
def supp_success(data, r, out, default_budget):
    budgets = np.unique(np.round(np.logspace(0, 4, 240)).astype(int))
    by_q = data[r]["by_query"]
    either = 100 * sum(any(m[x]["result"] == "FULL" for x in METHODS) for m in by_q.values()) / len(by_q)
    fig, ax = plt.subplots(figsize=SINGLE)
    for m in METHODS:
        ax.semilogx(budgets, success_curve(by_q, m, budgets), color=COLORS[m], linewidth=2.5)
    ax.axhline(either, color=MUTED, linewidth=1.0, linestyle=(0, (1, 2)))
    ax.text(budgets[-1], either + 1.5, "solved by either", ha="right", va="bottom", fontsize=7, color=MUTED)
    ax.axvline(default_budget, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xlim(1, budgets[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("IK Iteration Budget per Point")
    ax.set_ylabel("Full Trajectories (%)")
    ax.set_title(f"Success Rate vs. IK Budget - {ROBOT_NAMES[r]}")
    method_legend(ax, "lower right")
    save(fig, out, f"supp_success_vs_budget_{r}")


def supp_iters_by_tau(data, r, out):
    pts = defaultdict(dict)
    for p in data[r]["points"]:
        pts[(int(p["query"]), int(p["point"]))][p["method"]] = p
    groups = {m: {t: [] for t in range(1, 5)} for m in METHODS}
    for d in pts.values():
        if len(d) == 2 and all(d[x]["converged"] == "1" for x in METHODS):
            for m in METHODS:
                groups[m][int(d[m]["tau"])].append(int(d[m]["iterations"]))
    fig, ax = plt.subplots(figsize=SINGLE)
    for i, m in enumerate(METHODS):
        pos = [t + (i - 0.5) * 0.36 for t in range(1, 5)]
        bp = ax.boxplot([groups[m][t] for t in range(1, 5)], positions=pos, widths=0.3, whis=(5, 95),
                        showfliers=False, patch_artist=True, medianprops=dict(color=INK, linewidth=1.4))
        for box in bp["boxes"]:
            box.set(facecolor=COLORS[m], edgecolor=COLORS[m], alpha=0.9)
        for part in ("whiskers", "caps"):
            for line in bp[part]:
                line.set(color=COLORS[m], linewidth=1.2)
    ax.set_yscale("log")
    ax.set_ylim(1, 2e4)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([f"$\\tau$ = {t}" for t in range(1, 5)])
    ax.set_ylabel("IK Iterations per Point")
    ax.set_title(f"Iterations by Task Offset - {ROBOT_NAMES[r]}")
    method_legend(ax, "upper left")
    save(fig, out, f"supp_iters_by_tau_{r}")


def supp_planning_time(data, r, out, history):
    by_q = data[r]["by_query"]
    qs = [q for q in full_by_both(by_q) if q >= history]
    fig, ax = plt.subplots(figsize=SINGLE)
    for m in METHODS:
        t = np.sort([int(by_q[q][m]["planning_time_us"]) / 1000.0 for q in qs])
        ax.semilogx(t, 100 * np.arange(1, len(t) + 1) / len(t), color=COLORS[m], linewidth=2.5)
        med = float(np.median(t))
        ax.plot([med], [50], "o", color=COLORS[m], markersize=5, markeredgecolor="white", markeredgewidth=0.8)
        ax.annotate(f"{med:.3f} ms" if med < 1 else f"{med:.2f} ms", (med, 50), xytext=(6, -10),
                    textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xlim(0.1, 2000)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Planning Time per Query (ms)")
    ax.set_ylabel("Cumulative Share (%)")
    ax.set_title(f"Planning Time - {ROBOT_NAMES[r]}")
    method_legend(ax, "lower right")
    save(fig, out, f"supp_planning_time_{r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="main benchmark run (one sub-directory per robot)")
    p.add_argument("--order-root", required=True, help="validation run with tight closure thresholds")
    p.add_argument("--out", default=None, help="output directory (default: <root>/figures)")
    p.add_argument("--robots", nargs="+", default=["ur5", "spot", "kinova"])
    p.add_argument("--history", type=int, default=100, help="--history used for the main run")
    p.add_argument("--default-budget", type=int, default=200)
    a = p.parse_args()
    out = a.out or os.path.join(a.root, "figures")
    os.makedirs(out, exist_ok=True)

    data = load_main(a.root, a.robots)
    order_rows = {r: read(os.path.join(a.order_root, r, "bench_iters.csv")) for r in a.robots}
    order_points = {r: read(os.path.join(a.order_root, r, "bench_points.csv")) for r in a.robots}

    fig_success_vs_budget(data, a.robots, out, a.default_budget)
    q = fig_convergence_order(order_rows, a.robots, out)
    pairs = rate_pairs(order_rows, order_points, a.robots)
    corr, med = fig_rate_validation(pairs, out)
    print(table_tex(data, a.robots, out, a.default_budget, a.history))
    for r in a.robots:
        supp_success(data, r, out, a.default_budget)
        supp_iters_by_tau(data, r, out)
        supp_planning_time(data, r, out, a.history)
    print(f"Convergence order: projection {q['projection']:.2f}, loop closure {q['loop_closure']:.2f}")
    print(f"Rate validation: n = {len(pairs)}, correlation {corr:.4f}, median |measured - predicted| {med:.1e}")
    print(f"Saved figures and table to {out}")


if __name__ == "__main__":
    main()
