"""Plot the complete evaluation archives from scuc_nsga3.py. No new solves."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

PANELS = {
    "SCUC-UCJL30": ("UnitCommitment.jl  /  Case30", "30 buses · 38 outages · 36 h",
                    "Peak absolute line flow (MW)", 1),
    "PGLIB-UC-RTS": ("IEEE PES PGLib-UC  /  RTS-GMLC", "73 thermal units · 48 h",
                     "Thermal starts (count)", 1),
    "SCUC-GMLC-3D": ("RTS-GMLC  /  3 block prices", "73 buses · 36 h", "CO₂ (kt)", 1000),
    "SCUC-GMLC-36D": ("RTS-GMLC  /  36 hourly prices", "73 buses · 36 h", "CO₂ (kt)", 1000),
    "SCUC-RTS24": ("RTS-24  /  Emissions", "24 buses · 6 h", "CO₂ (t)", 1),
    "SCUC-RTS24-SPEED": ("RTS-24  /  Solve time", "24 buses · 6 h", "Solve time (s)", 1),
}
INK, GREY, LIGHT = "#112d46", "#496276", "#a6b9c9"
BLUE, TEAL, AMBER = "#205daa", "#007b75", "#c35013"


def front_mask(points):
    """Minimize both coordinates. Equal values do not dominate each other."""
    return np.array([not np.any((points <= y).all(1) & (points < y).any(1)) for y in points])


def read_report(folder, name):
    r = json.loads((folder / (name + ".json")).read_text(encoding="utf8"))
    if r["problem"] != name or r["method"] != "nsga3" or r["backend"] != "libmoon":
        raise ValueError(f"Unexpected search in {name}")
    rows = r["evaluations"]
    y = np.asarray([row["objectives"] for row in rows])
    if len(y) != r["population"] * r["generations"] or not np.isfinite(y).all():
        raise ValueError(f"Incomplete archive for {name}")
    mask = front_mask(y)
    front = np.unique(y[mask], axis=0)
    np.testing.assert_allclose(front, sorted(r["front"]), rtol=1e-11)
    return r, y, mask, front


def legend(fig, y):
    styles = [(LIGHT, LIGHT, "Other evaluations"), (TEAL, TEAL, "Nondominated"),
              ("none", AMBER, "Time limit reached")]
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=7,
                      markerfacecolor=fill, markeredgecolor=edge, markeredgewidth=1.5,
                      label=label) for fill, edge, label in styles]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.045, y),
               frameon=False, ncol=3, handletextpad=0.4, columnspacing=2.0,
               labelcolor=GREY, fontsize=10, borderaxespad=0)


def panel(ax, archive, index, limits=None, single=False):
    report, y, mask, front = archive
    name = report["problem"]
    title, subtitle, second, scale = PANELS[name]
    limited = np.array([row["time_limit"] for row in report["evaluations"]], dtype=bool)
    cost = y[:, 0] / 1000
    other = y[:, 1] / scale
    size = 60 if single else 34
    ax.grid(color="#e4ebf1", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#becbd7")
    ax.scatter(cost[~mask], other[~mask], s=size * 0.8, c=LIGHT, edgecolors="white", lw=0.55)
    if len(front) > 1:
        ax.step(front[:, 0] / 1000, front[:, 1] / scale, where="post",
                color=TEAL, alpha=0.55, linewidth=1.2)
    ax.scatter(cost[mask], other[mask], s=size, c=TEAL, edgecolors="white", lw=0.75, zorder=4)
    ax.scatter(cost[limited], other[limited], s=size * 2.0, facecolors="none",
               edgecolors=AMBER, linewidths=1.0, zorder=5)
    ax.set_xlabel("Operating cost (USD thousands)", color=INK, labelpad=6)
    ax.set_ylabel(second, color=INK, labelpad=7)
    ax.tick_params(colors=GREY, length=0, pad=6, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    if name.endswith("SPEED"):
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 30])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_ylabel("Solve time (s, log scale)", color=INK, labelpad=7)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=name == "PGLIB-UC-RTS"))
    if np.ptp(cost) > 15:
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.margins(x=0.08, y=0.14)
    if limits is not None:
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    # Cost and starts can both be much larger for early time-limited incumbents.
    # Retain the full scale, with a magnified view of the actual front.
    if name == "PGLIB-UC-RTS" and 1 < len(front) <= 3 and np.ptp(front[:, 0]) < 0.2 * np.ptp(y[:, 0]):
        inset = ax.inset_axes([0.13, 0.49, 0.43, 0.35])
        inset.set_facecolor("#f6f9fc")
        inset.step(front[:, 0] / 1000, front[:, 1], where="post", color=TEAL, lw=1.1)
        inset.scatter(front[:, 0] / 1000, front[:, 1], s=size, c=TEAL, edgecolor="white", zorder=3)
        inset.scatter(cost[mask & limited], other[mask & limited], s=size * 2,
                      facecolors="none", edgecolors=AMBER, linewidths=1.0, zorder=4)
        inset.set_title("Front detail", loc="left", size=9, weight="bold", color=INK)
        inset.set_xticks(front[:, 0] / 1000)
        inset.xaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
        inset.set_yticks(front[:, 1])
        inset.margins(x=0.24, y=0.38)
        inset.tick_params(colors=GREY, labelsize=8, length=0, pad=4)
        for side in inset.spines.values():
            side.set_color("#d2dce6")
    if not single:
        ax.text(0, 1.175, f"{index:02d}   {title}", fontsize=13, color=INK,
                transform=ax.transAxes, fontweight="bold")
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=10, color=GREY)
    ax.text(1, 1.055, f"{len(front)} front points  /  {len(y)} trials",
            transform=ax.transAxes, ha="right", fontsize=10, fontweight="bold", color=TEAL)


def shared_limits(reports):
    pair = np.vstack([a[1] for name, a in reports.items() if "GMLC-" in name]) / 1000
    margin = np.ptp(pair, axis=0) * [0.08, 0.14]
    return np.column_stack((pair.min(0) - margin, pair.max(0) + margin))


def summary(reports, out):
    limits = shared_limits(reports)
    fig, axes = plt.subplots(3, 2, figsize=(15, 13.2))
    fig.subplots_adjust(left=0.078, right=0.97, top=0.815, bottom=0.103, hspace=0.78, wspace=0.25)
    fig.text(0.05, 0.958, "LIBMOON+    /    POWER SYSTEMS", color=BLUE, weight="bold", size=11)
    fig.text(0.05, 0.916, "NSGA-III  ·  Sampled Pareto fronts", color=INK, size=24, weight="bold")
    legend(fig, 0.88)
    fig.text(0.965, 0.88, "Minimize both axes   ·   Seed 7   ·   3 generations",
             color=GREY, size=10, va="center", ha="right")
    for i, ((name, archive), ax) in enumerate(zip(reports.items(), axes.flat), 1):
        panel(ax, archive, i, limits if "GMLC-" in name else None)
    fig.text(0.05, 0.033, "Steps show the lowest observed second objective within each cost budget. "
             "Only dots are evaluated schedules.", color=GREY, size=10)
    fig.text(0.05, 0.015, "Time-limited solutions passed feasibility checks. "
             "The 3D and 36D panels share scales. Solve times depend on machine load.",
             color=GREY, size=10)
    fig.savefig(out / "scuc-nsga3.png", dpi=170)
    return fig


def render(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    reports = {name: read_report(folder, name) for name in PANELS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": False})
    summary_fig = summary(reports, out)
    with PdfPages(out / "scuc-nsga3.pdf", metadata={"Title": "LibMOON+ | NSGA-III power systems"}) as pdf:
        pdf.savefig(summary_fig)
        plt.close(summary_fig)
        for i, (name, archive) in enumerate(reports.items(), 1):
            fig, ax = plt.subplots(figsize=(10, 6.8))
            fig.subplots_adjust(left=0.115, right=0.96, top=0.72, bottom=0.18)
            fig.text(0.05, 0.94, f"NSGA-III    /    {name}    /    SEED 7", color=BLUE, weight="bold")
            fig.text(0.05, 0.875, PANELS[name][0], color=INK, weight="bold", size=20)
            legend(fig, 0.822)
            panel(ax, archive, i, single=True)
            gap = max(row["gap"] for row in archive[0]["evaluations"])
            fig.text(0.05, 0.045, f"Both objectives minimized   ·   Largest reported MIP gap {gap:.2%}"
                     "   ·   Steps show the observed cost-budget envelope.", color=GREY, size=10)
            fig.savefig(out / f"{name}.png", dpi=170)
            pdf.savefig(fig)
            plt.close(fig)
    with (out / "evaluations.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["problem", "trial", "generation", "cost_usd", "second_objective",
                         "value", "nondominated", "mip_gap", "time_limit", "max_residual", "policy"])
        for name, (report, y, mask, _) in reports.items():
            for j, row in enumerate(report["evaluations"]):
                writer.writerow([name, j + 1, 1 + j // report["population"], y[j, 0],
                                 report["objectives"][1], y[j, 1], int(mask[j]), row["gap"],
                                 row["time_limit"], row["max_residual"], json.dumps(row["x"])])
    with ZipFile(out / "scuc-nsga3.zip", "w", ZIP_DEFLATED) as bundle:
        for name in PANELS:
            bundle.write(folder / f"{name}.json", f"archives/{name}.json")
            bundle.write(out / f"{name}.png", f"figures/{name}.png")
        for name in ("evaluations.csv", "scuc-nsga3.pdf", "scuc-nsga3.png"):
            bundle.write(out / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("results/scuc/nsga3"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.archives, args.out)
