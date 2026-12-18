"""Draw the three article figures from verified GPU times. Requires matplotlib."""
import csv
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
ARCHIVE = RESULTS / "algorithm_experiments_2026-12-18.zip"
INK = "#162F3E"
SLATE = "#455F71"
TEAL = "#006E67"
RUST = "#B34C23"
GRID = "#D5E0E2"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                    "text.color": INK, "axes.labelcolor": SLATE, "axes.edgecolor": GRID,
                    "xtick.color": SLATE, "ytick.color": INK, "xtick.labelsize": 9,
                    "axes.spines.top": False, "axes.spines.right": False,
                    "axes.spines.left": False, "axes.spines.bottom": False,
                    "xtick.major.size": 0, "ytick.major.size": 0, "svg.hashsalt": "vulkan-study"})


def write(fig, key):
    svg = HERE / f"{key}.svg"
    fig.savefig(svg, metadata={"Date": None})
    # Matplotlib leaves spaces after coordinates in multiline SVG paths.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8", newline="\n")
    # The print edition uses the same chart at 300 dpi.
    (RESULTS / "scaling-study").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / f"scaling-study/{key}.png", dpi=300)
    plt.close(fig)


def get_samples(exp, n, v):
    with ZipFile(ARCHIVE) as z:
        data = json.loads(z.read(f"experiments/{exp}/results/tables/benchmark_results.json"))
    matches = sorted((r["iteration"], r["gpu_ms"]) for r in data["rows"]
                     if (r["problem_size"], r["variant"]) == (n, v) and r["correctness_pass"])
    if [i for i, t in matches] != list(range(20)):
        raise ValueError(f"{v} incomplete")
    return [t for i, t in matches]


def particles():
    fig, ax = plt.subplots(figsize=(8, 2.85))
    fig.subplots_adjust(left=.205, right=.985, top=.80, bottom=.22)
    ax.set_xlim(0, 2.61)
    ax.set_ylim(2.49, -.5)
    ax.set_yticks(range(3), ["Scattered", "Grouped by cell", "Spatial order"])
    ax.tick_params(axis="y", pad=10)
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5])
    ax.set_xlabel("Median GPU time per particle (ns)", labelpad=5)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.set_axisbelow(True)
    for n, offset, color in [(262144, -.165, SLATE), (1048576, .165, TEAL)]:
        names = ("scattered_particles", "grouped_cells", "spatial_order")
        ns = [median(get_samples("54_particle_simulation", n, v)) * 1e6 / n for v in names]
        ax.barh([i+offset for i in range(3)], ns, .26, color=color, label=f"{n:,} particles")
        for i, value in enumerate(ns):
            ax.text(value+.04, i+offset, f"{value:.3f}", va="center", color=color, weight="bold", size=9)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.01), ncol=2, frameon=False, handlelength=1)
    write(fig, "particles")


def trace():
    v = get_samples("52_convolution", 2074439, "tile_interior")
    t = [x*1000 for x in v]
    fig, ax = plt.subplots(figsize=(8, 2.55))
    fig.subplots_adjust(left=.10, right=.984, top=.91, bottom=.235)
    ax.set_xlim(.55, 20.45)
    ax.set_ylim(65.5, 84.2)
    ax.set_xticks([1, 5, 10, 12, 15, 20])
    ax.set_yticks([68, 72, 76, 80, 84])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.set_xlabel("Timed iteration", labelpad=5)
    ax.set_ylabel("GPU time (µs)", labelpad=10)
    ax.axvline(11.5, lw=1, color=SLATE, ls=(0, (3, 3)))
    ax.plot(range(1,21), t, color=SLATE, lw=1.2)
    ax.scatter(range(1,21), t, s=44, c=[TEAL]*11+[RUST]*9, edgecolor="white", lw=.9, zorder=3)
    for x, y, segment, color in [(5.9,72.9,t[:11],TEAL), (16,76.8,t[11:],RUST)]:
        ax.text(x, y, f"{min(segment):.2f} to {max(segment):.2f} µs", ha="center",
                va="center", weight="bold", color=color)
    write(fig, "convolution")


def rates():
    paths = [
        ("49","Vector add / scalar","scalar"), ("50","SAXPY / scalar","scalar_r1"),
        ("33","Transpose / tiled","tiled_transpose"), ("51","Matmul / both","tile_both"),
        ("21","Reduction / tree","shared_tree"), ("22","Scan / 8 per lane","items_per_thread_8"),
        ("23","Hot bin / shared","privatized_shared_hot_bin_90"), ("52","Filter / halo","tile_halo"),
        ("34","Radix / 4 bits","4bit_8pass"), ("53","Sparse / local","local_rows"),
        ("54","Particles / ordered","spatial_order"), ("55","Inference / fused","fp16_fused")]
    with (HERE/"comparison.csv").open(encoding="utf-8") as f:
        rows = {(r["experiment_id"][:2],r["variant"]):r for r in csv.DictReader(f)}
    fig, ax = plt.subplots(figsize=(8, 4.9))
    fig.subplots_adjust(left=.28, right=.766, top=.865, bottom=.13)
    ax.set_xlim(-10.5,15.5)
    ax.set_ylim(11.6,-.6)
    ax.set_xticks([-10,-5,0,5,10,15])
    ax.set_xlabel("Change in throughput (%)", labelpad=6)
    ax.set_yticks(range(12), [f"{id}   {label}" for id,label,_ in paths], fontsize=9.4)
    ax.tick_params(axis="y", pad=10)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.axvline(0,color=SLATE,lw=1)
    for i, (eid, _, key) in enumerate(paths):
        row = rows[eid,key]
        a, b = [float(row[k+"_rate_change_pct"]) for k in ("historical","matched")]
        ax.axhline(i+.5, xmin=-.55, xmax=1.46, clip_on=False, lw=.5, color="#E3ECEE")
        ax.plot([a,b],[i,i],color="#93A7AC",lw=1.8,zorder=2)
        ax.scatter(a,i,s=68,facecolor="white",edgecolor=RUST,lw=1.6,zorder=3)
        ax.scatter(b,i,s=37,facecolor=TEAL,edgecolor="white",lw=.6,zorder=4,marker="D")
        for x, value,color in ((1.205,a,RUST),(1.44,b,TEAL)):
            ax.text(x,i,f"{value:+.2f}%",va="center",ha="right",size=9.3,color=color,
                    weight="bold",transform=ax.get_yaxis_transform())
    for x, label, color in ((1.205,"Historical",RUST),(1.44,"Matched",TEAL)):
        ax.text(x,-.79,label,ha="right",va="bottom",fontsize=9,color=color,
                transform=ax.get_yaxis_transform(),weight="bold")
    ax.legend(handles=[Line2D([],[],marker="o",mec=RUST,mew=1.5,mfc="white",ls="",label="Historical"),
                       Line2D([],[],marker="D",mec=TEAL,mfc=TEAL,ls="",label="Matched sizes")],
              loc="lower left",bbox_to_anchor=(-.56,1.008),frameon=False,ncol=2,handlelength=1)
    write(fig,"rates")


if __name__ == "__main__":
    particles()
    trace()
    rates()
