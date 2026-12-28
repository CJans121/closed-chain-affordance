#!/usr/bin/env python3
"""Plot the IK diagnostics written by cc_affordance_planner_ik_stats.

Reads ik_points.csv and ik_iters.csv and saves three figures (PNG and PDF):
  ik_convergence     closure error and secondary-joint error vs. iteration at one trajectory point
  ik_iters_per_point IK iterations at each trajectory point of one task
  ik_iters_per_task  total IK iterations per task, failed points marked

Usage:
  python3 plot_ik_stats.py --dir <csv dir> [--task rot_tau1_home] [--point 5] [--out <dir>]
                           [--eps-ang 1e-4] [--eps-lin 1e-5]
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1 and 2 of the validated default palette (light surface)
COLORS = {"projection": "#257de0", "loop_closure": "#f47230"}
LABELS = {"projection": "Projection (CCA)", "loop_closure": "Loop closure"}
MARKERS = {"projection": "o", "loop_closure": "s"}
METHODS = ["projection", "loop_closure"]
TEXT = "#191919"
QUIET = "#666666"
GRID = "#e5e5e5"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(QUIET)
    ax.tick_params(colors=QUIET, labelcolor=TEXT, labelsize=9)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(iters, task, point, eps_ang, eps_lin, out):
    rows = [r for r in iters if r["task"] == task and int(r["point"]) == point]
    if not rows:
        raise SystemExit(f"No iteration data for task '{task}', point {point}")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=False)
    panels = [
        ("closure_err_ang", "Closure error, angular (rad)", eps_ang),
        ("closure_err_lin", "Closure error, linear (m)", eps_lin),
        ("theta_s_err", r"Secondary joint error $\|\theta_{sd}-\theta_s\|_\infty$", None),
    ]
    for ax, (col, ylabel, eps) in zip(axes, panels):
        for m in METHODS:
            pts = [(int(r["iteration"]), float(r[col])) for r in rows if r["method"] == m and float(r[col]) > 0]
            if pts:
                x, y = zip(*pts)
                ax.semilogy(x, y, color=COLORS[m], marker=MARKERS[m], markersize=5, linewidth=2, label=LABELS[m])
        if eps is not None:
            ax.axhline(eps, color=QUIET, linewidth=1, linestyle="--")
            ax.annotate("threshold", (ax.get_xlim()[1], eps), xytext=(-4, 4), textcoords="offset points",
                        ha="right", fontsize=8, color=QUIET)
        if col == "theta_s_err":
            ax.annotate("Loop closure: 0 by construction\n(secondary joints pinned)", (0.97, 0.95),
                        xycoords="axes fraction", ha="right", va="top", fontsize=8, color=QUIET)
        ax.set_xlabel("Iteration i", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.xaxis.get_major_locator().set_params(integer=True)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle(f"IK convergence at point {point} of {task}", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "ik_convergence")


def plot_iters_per_point(points, task, out):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for m in METHODS:
        rows = [r for r in points if r["task"] == task and r["method"] == m]
        x = [int(r["point"]) for r in rows]
        y = [int(r["iterations"]) for r in rows]
        ax.plot(x, y, color=COLORS[m], marker=MARKERS[m], markersize=5, linewidth=2, label=LABELS[m])
        failed = [(int(r["point"]), int(r["iterations"])) for r in rows if r["converged"] == "0"]
        if failed:
            fx, fy = zip(*failed)
            ax.scatter(fx, fy, facecolors="white", edgecolors=COLORS[m], s=60, zorder=3, linewidths=1.5)
    ax.set_xlabel("Trajectory point", fontsize=9)
    ax.set_ylabel("IK iterations", fontsize=9)
    ax.set_ylim(bottom=0)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    ax.set_title(f"IK iterations per point, {task} (hollow = did not converge)", fontsize=10, color=TEXT,
                 loc="left")
    fig.tight_layout()
    save(fig, out, "ik_iters_per_point")


def plot_iters_per_task(points, out):
    tasks = list(dict.fromkeys(r["task"] for r in points))
    total = defaultdict(int)
    failed = defaultdict(int)
    count = defaultdict(int)
    for r in points:
        key = (r["method"], r["task"])
        total[key] += int(r["iterations"])
        count[key] += 1
        failed[key] += r["converged"] == "0"

    fig, ax = plt.subplots(figsize=(max(6, 1.0 * len(tasks)), 3.6))
    width = 0.38
    for i, m in enumerate(METHODS):
        xs = [t + (i - 0.5) * width for t in range(len(tasks))]
        ys = [total[(m, t)] for t in tasks]
        bars = ax.bar(xs, ys, width=width - 0.04, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=1)
        for b, t in zip(bars, tasks):
            n_fail, n = failed[(m, t)], count[(m, t)]
            if n_fail:
                b.set_hatch("///")
                b.set_facecolor("white")
                b.set_edgecolor(COLORS[m])
                ax.annotate(f"{n_fail}/{n}\nfailed", (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=QUIET)
    ax.set_yscale("log")
    ax.set_ylim(top=max(total.values()) * 4)  # headroom for the "failed" labels
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Total IK iterations (log)", fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    ax.set_title("Total IK iterations per task (hatched = some points did not converge;\n"
                 "failed points run to ik_max_itr, so their counts are capped)", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    save(fig, out, "ik_iters_per_task")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=".", help="directory with ik_points.csv and ik_iters.csv")
    p.add_argument("--task", default="rot_tau1_home", help="task for the per-point and convergence plots")
    p.add_argument("--point", type=int, default=5, help="trajectory point for the convergence plot")
    p.add_argument("--out", default=None, help="output directory (default: --dir)")
    p.add_argument("--eps-ang", type=float, default=1e-4, help="angular closure threshold to draw")
    p.add_argument("--eps-lin", type=float, default=1e-5, help="linear closure threshold to draw")
    a = p.parse_args()
    out = a.out or a.dir
    os.makedirs(out, exist_ok=True)

    points = read_csv(os.path.join(a.dir, "ik_points.csv"))
    iters = read_csv(os.path.join(a.dir, "ik_iters.csv"))
    plot_convergence(iters, a.task, a.point, a.eps_ang, a.eps_lin, out)
    plot_iters_per_point(points, a.task, out)
    plot_iters_per_task(points, out)
    print(f"Saved ik_convergence, ik_iters_per_point, ik_iters_per_task (.png, .pdf) to {out}")


if __name__ == "__main__":
    main()
