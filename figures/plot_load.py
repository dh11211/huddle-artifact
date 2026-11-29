"""Fig. fig:load: query p99 of the whole read against offered load as a multiple of the model knee.

Sources: load_runs/raw/knee/curve_extract.txt (up to the knee, 0.25 to 1.10 of the knee, m 1) and
timed_runs/load_summary.txt (past the knee, 1.5 to 4 times the knee, m 1). The m 50 points of
the first file and the long 0.9 schedules of the second are not plotted.
"""
import re

from style import LOAD, RES, OUT, COLUMN_IN, plt

pts = {}  # (store, workers, draw) -> {load: p99}
for line in (LOAD / "raw" / "knee" / "curve_extract.txt").read_text().splitlines():
    m = re.match(r"(Amazon users|Agent_), (\d) workers?, (uniform|records), m=1 \| ([\d.]+) \|.*p99 ([\d.]+)", line)
    if m:
        store = "amazon" if m[1] == "Amazon users" else "agent"
        pts.setdefault((store, int(m[2]), m[3]), {})[("lo", float(m[4]))] = float(m[5])
for line in (RES / "timed_runs" / "load_summary.txt").read_text().splitlines():
    m = re.match(r"load_\S+_over_p\d+ \| (amazon|agent)_(uniform|records) \| \w+ (\d) 1 ([\d.]+) 1 own \|[^|]*\|[^|]*\| "
                 r"[\d.]+ / ([\d.]+) ", line)
    if m:
        store = "amazon" if m[1] == "amazon" else "agent"
        pts.setdefault((store, int(m[3]), m[2]), {})[("hi", float(m[4]))] = float(m[5])

fig = plt.figure(figsize=(COLUMN_IN, 2.0))
L, B, W, H, GAP = 0.11, 0.17, 0.425, 0.63, 0.04
styles = {(1, "uniform"): ("o", "-", "black"), (7, "uniform"): ("o", "--", "white"),
          (1, "records"): ("s", "-", "black"), (7, "records"): ("s", "--", "white")}
names = {"uniform": "uniform", "records": "record-weighted"}
for i, (store, title) in enumerate((("amazon", "(a) Amazon store"), ("agent", "(b) Agent store"))):
    ax = fig.add_axes([L + i * (W + GAP), B, W, H])
    ax.axvspan(1.10, 1.5, color="0.88", lw=0, zorder=0)
    for (workers, draw), (mk, ls, fill) in styles.items():
        d = pts[(store, workers, draw)]
        for build in ("lo", "hi"):
            xs = sorted(x for b, x in d if b == build)
            lab = (f"{workers} worker{'s' if workers > 1 else ''}, {names[draw]}" if build == "lo" else None)
            ax.plot(xs, [d[(build, x)] for x in xs], ls, marker=mk, color="black", mfc=fill, mew=0.6, label=lab,
                    lw=0.7 if draw == "uniform" else 0.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.21, 4.7)
    ax.set_ylim(15, 40000)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlabel("Offered load / model knee")
    ax.text(0.04, 0.96, title, transform=ax.transAxes, va="top", ha="left")
    ax.text(0.52, 0.83, "up to knee", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6)
    ax.text(1.62, 0.83, "past knee", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6)
    if i == 0:
        ax.set_ylabel("Query p99 (ms)")
        h, labs = ax.get_legend_handles_labels()
    else:
        ax.set_yticklabels([])
fig.legend(h, labs, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.6,
           columnspacing=1.2, borderpad=0.3).get_frame().set_linewidth(0.4)
fig.savefig(OUT / "fig_load.pdf")
with open(OUT / "src" / "fig_load_points.txt", "w") as f:
    for k, d in sorted(pts.items()):
        for (b, x) in sorted(d, key=lambda t: t[1]):
            f.write(f"{k[0]} {k[1]} {k[2]} {b} {x} {d[(b, x)]}\n")
print("wrote fig_load.pdf", sum(len(d) for d in pts.values()), "points")
