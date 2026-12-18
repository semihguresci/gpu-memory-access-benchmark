"""Rebuild article figures after running analyze_profiles.py and particle_test.py."""

import csv
from statistics import median

from figures import GRID, HERE, INK, RUST, SLATE, TEAL, plt, write
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def crossover():
    entries = [("fp16_split", "Packed FP16 weights"), ("spatial_order", "Spatial order"),
               ("grouped_cells", "Grouped cells"), ("local_rows", "Local rows"),
               ("blocked_rows", "16-row blocks")]
    rows = {(r["variant"], r["size"]): r for r in read("profile_summary.csv")}
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    fig.subplots_adjust(left=.245, right=.985, bottom=.19, top=.855)
    ax.set_xscale("log")
    ax.set_xlim(.8, 820)
    ax.set_ylim(-.5, len(entries) - .5)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500], [1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(len(entries)), [label for _, label in reversed(entries)])
    ax.set_xlabel("Uses of one prepared layout  ·  log scale", labelpad=8)
    ax.grid(axis="x", color=GRID, lw=.7)
    for i, (variant, _) in enumerate(reversed(entries)):
        for dy, label, color, marker in ((.14, "small", RUST, "o"), (-.14, "large", TEAL, "D")):
            r = rows[variant, label]
            if r["gpu_wins"] != r["launches"]:
                raise ValueError(f"{variant} has launches without a finite crossover")
            lo, mid, hi = [int(r[k]) for k in ("min_winning_reuses", "gpu_first_win", "max_winning_reuses")]
            y = i + dy
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(mid, y, marker=marker, markersize=6.5, color=color, markeredgecolor="white", markeredgewidth=.5)
            ax.text(hi * 1.12, y, str(mid), va="center", color=color, weight="bold", fontsize=9)
    handles = [Line2D([], [], color=col, marker=m, label=label) for col, m, label in
               [(RUST, "o", "Smaller input"), (TEAL, "D", "Larger input")]]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.02, 1))
    write(fig, "layout_payback")


def particle_blocks():
    records = read("particle_blocks.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65), gridspec_kw={"width_ratios": [1.32, 1]})
    fig.subplots_adjust(left=.065, right=.985, bottom=.20, top=.765, wspace=.23)
    labels = ["262,144", "1,048,576", "4,194,304"]
    for ax, title in zip(axes, ("GPU time per particle  ·  ns", "Spatial speedup  ·  ×")):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=INK, pad=11)
        ax.set_xticks(range(3), labels)
        ax.set_xlim(-.48, 2.48)
        ax.set_xlabel("Particles", labelpad=7)
        ax.grid(axis="y", color=GRID, lw=.65)
        ax.set_axisbelow(True)
    sizes = sorted({int(r["particles"]) for r in records})
    for j, (field, color, offset) in enumerate([("scattered_ms", RUST, -.17),
                                                ("spatial_ms", TEAL, .17), ("spatial_speedup", INK, 0)]):
        ax = axes[int(j == 2)]
        for idx, n in enumerate(sizes):
            x = idx + offset
            scale = 1 if j == 2 else 1e6 / n
            series = [float(r[field]) * scale for r in records if int(r["particles"]) == n]
            for k, point in enumerate(series):
                ax.scatter(x + (k - 5.5) * .017, point, s=12, color=color, alpha=.45, linewidths=0)
            value = median(series)
            ax.plot([x - .115, x + .115], [value, value], color=color, lw=2)
            ax.annotate(f"{value:.2f}", (x, max(series)), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", color=color, fontsize=9, weight="bold")
    for ax in axes:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
    axes[1].axhline(1, color=SLATE, ls="--", lw=.85)
    fig.legend(handles=[Line2D([], [], marker="o", color=col, ls="", label=label)
                        for col, label in [(RUST, "Scattered"), (TEAL, "Spatial order")]],
               loc="upper left", bbox_to_anchor=(.04, .995), ncol=2, frameon=False, handletextpad=.2)
    write(fig, "particle_blocks")


if __name__ == "__main__":
    crossover()
    particle_blocks()
