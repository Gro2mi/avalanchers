"""Bar chart of execution times for the two Brienz benchmarks.

Reproduces the RAMMS / AvaFrame com1DFA / DAMPM comparison figure and adds
avalanchers. The avalanchers bars are split into simulation and the rest
(setup and I/O: GPU connection, loading, preparation and writing);
the bar is split side by side, with widths proportional to the two times.
Speed-up factors are given relative to the avalanchers total.

Usage:
    python plot_brienz_benchmarks.py [--b1 0.72] [--b1-io 0.26] [--b2 2.15] [--b2-io 0.18]
                                     [--out figures/brienz_benchmarks]

The figure is written as both PDF and PNG; any suffix on --out is replaced.

The default times are the best attempts on an RTX 5090 (2026-12-23, avalanchers
0.4.4, zarr output without fsync, Benchmark 2 in ensembles of 100).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MIN = 60.0
HOUR = 3600.0
Y_MIN = 0.1  # bottom of the y axis (s)
THIN = " "  # thin space between number and unit

# Reference timings (s) from the published comparison figure.
REFERENCE = {
    "RAMMS": (46 * MIN, 7.8 * HOUR),
    "AvaFrame com1DFA": (11 * MIN, 58 * MIN),
    "DAMPM": (40.0, 52.0),
}

COLORS = {
    "RAMMS": "#8c8c8c",
    "AvaFrame com1DFA": "#c8c8c8",
    "DAMPM": "#009e73",
    "avalanchers": "#d55e00",
}

HARDWARE_NOTE = (
    "RAMMS, AvaFrame com1DFA, DAMPM: Intel Core i9-14900K (CPU)"
    "   \u00b7   avalanchers: NVIDIA RTX 5090 (GPU)"
)

IO_STYLE = {
    "facecolor": "#f2b48c",
    "edgecolor": "black",
    "hatch": "////",
    "linewidth": 1,
    "zorder": 3,
}

TITLES = [
    ("Benchmark 1", f"1 simulation\n1{THIN}m resolution\n1 CPU thread vs. 1 GPU"),
    ("Benchmark 2", f"1000 simulations\n5{THIN}m resolution\n32 CPU threads vs. 1 GPU"),
]


def format_time(seconds: float) -> str:
    if seconds < MIN:
        digits = 0 if float(seconds).is_integer() else 1 if seconds >= 10 else 2
        value = f"{seconds:.{digits}f}"
        return f"{value}{THIN}s"
    if seconds < HOUR:
        return f"{seconds / MIN:.0f}{THIN}min"
    return f"{seconds / HOUR:.1f}{THIN}h"


def format_speedup(factor: float) -> str:
    if factor < 10:
        return f"{factor:.1f}×"
    if factor < 100:
        return f"{factor:.0f}×"
    return f"{round(factor, -1):.0f}×"


def plot(b1: float, b2: float, b1_io: float, b2_io: float, out: Path) -> None:
    times = dict(REFERENCE)
    times["avalanchers"] = (b1, b2)
    io_times = (b1_io, b2_io)
    codes = list(times)
    ref = "avalanchers"

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.72, bottom=0.19)

    width = 0.75
    gap = 1.6  # extra space between the two benchmark groups
    group_starts = [0.0, len(codes) + gap]

    for b, start in enumerate(group_starts):
        fastest = min(times[c][b] for c in codes)
        for i, code in enumerate(codes):
            x = start + i
            t = times[code][b]
            if code == ref:
                # Split the bar side by side: the widths are proportional to
                # simulation and I/O time, both parts reach the total time.
                io = io_times[b]
                w_sim = width * (t - io) / t
                left = x - width / 2
                ax.bar(left, t, w_sim, align="edge", color=COLORS[code],
                       edgecolor="black", linewidth=1, zorder=3)
                ax.bar(left + w_sim, t, width - w_sim, align="edge", **IO_STYLE)
                ax.annotate(
                    f"{format_time(io)}\n({io / t:.0%})",
                    (x + width / 2, (Y_MIN * t) ** 0.5),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=11,
                    color="#555555",
                )
            else:
                ax.bar(x, t, width, color=COLORS[code], edgecolor="black", linewidth=1, zorder=3)
            is_best = t == fastest
            ax.annotate(
                format_time(t),
                (x, t),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold" if is_best else "normal",
            )
            if code != ref:
                ax.annotate(
                    format_speedup(t / times[ref][b]),
                    (x, t),
                    xytext=(0, 20),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color="#555555",
                )

        center = start + (len(codes) - 1) / 2
        title, subtitle = TITLES[b]
        ax.text(center, 1.36, title, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontweight="bold")
        ax.text(center, 1.34, subtitle, transform=ax.get_xaxis_transform(),
                ha="center", va="top", linespacing=1.3)

    divider = group_starts[1] - (gap + 1) / 2
    ax.axvline(divider, color="#999999", linestyle="--", linewidth=1, zorder=1)

    ax.set_yscale("log")
    ticks = [0.1, 1, 10, MIN, 10 * MIN, HOUR, 10 * HOUR]
    ax.set_yticks(ticks, ["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "10 h"])
    ax.minorticks_off()
    ax.set_ylim(Y_MIN, 14 * HOUR)
    ax.set_ylabel("Execution time (log scale)")
    ax.yaxis.grid(True, color="#dddddd", linestyle="--", zorder=0)

    ax.set_xticks([])
    ax.set_xlim(-0.7, group_starts[1] + len(codes) + 0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [Patch(facecolor=COLORS[c], edgecolor="black", label=c) for c in codes]
    handles.append(Patch(label="setup and I/O", **{k: v for k, v in IO_STYLE.items()
                                                     if k not in ("zorder", "linewidth")}))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=len(codes) + 1, frameon=False, handlelength=1.4, columnspacing=1.5)
    fig.text(0.55, 0.045, HARDWARE_NOTE, ha="center", va="bottom", fontsize=11, color="#555555")

    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = out.with_suffix(suffix)
        fig.savefig(path, dpi=200)
        print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--b1", type=float, default=0.72, help="avalanchers total time, Benchmark 1 (s)")
    parser.add_argument("--b1-io", type=float, default=0.26, help="setup and I/O part of --b1 (s)")
    parser.add_argument("--b2", type=float, default=2.15, help="avalanchers total time, Benchmark 2 (s)")
    parser.add_argument("--b2-io", type=float, default=0.18, help="setup and I/O part of --b2 (s)")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).parent / "figures" / "brienz_benchmarks",
                        help="output path; written as .pdf and .png")
    args = parser.parse_args()
    plot(args.b1, args.b2, args.b1_io, args.b2_io, args.out)


if __name__ == "__main__":
    main()
