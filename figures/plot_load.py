"""Fig. 3: query p99 of the whole read against offered load as a multiple of the model knee.

Sources, data/rep<r>/ (three replicates): load_to_knee.txt (0.25 to 1.10 times the knee) and load_past_knee.txt
(1.5 to 4 times), the rows with one insert per query. Each point is the median over the replicates, with a bar from
the smallest to the largest of the three.
"""
import re
from statistics import median

from style import RES, OUT, COLUMN_IN, plt

ROW = re.compile(r"\S+_m1(?:_over)?_p\d+ \| (amazon|agent)_(uniform|records) \| huddle (\d) 1 ([\d.]+) \d+ own \|[^|]*\|[^|]*\| "
                 r"[\d.]+ / ([\d.]+) ")

reps = {}  # (store, workers, draw) -> {load: [p99 per replicate]}
for r in (1, 2, 3):
    for name in ("load_to_knee.txt", "load_past_knee.txt"):
        seen = set()
        for line in (RES / f"rep{r}" / name).read_text().splitlines():
            m = ROW.match(line)
            if m and (label := line.split(" | ")[0]) not in seen:
                seen.add(label)
                store = "amazon" if m[1] == "amazon" else "agent"
                reps.setdefault((store, int(m[3]), m[2]), {}).setdefault(float(m[4]), []).append(float(m[5]))
assert len(reps) == 8 and all(len(d) == 9 and all(len(v) == 3 for v in d.values()) for d in reps.values())
pts = {k: {x: median(v) for x, v in d.items()} for k, d in reps.items()}
rng = {k: {x: (min(v), max(v)) for x, v in d.items()} for k, d in reps.items()}

fig = plt.figure(figsize=(COLUMN_IN, 1.78))
L, B, W, H, GAP = 0.165, 0.2, 0.398, 0.55, 0.037
styles = {(1, "uniform"): ("o", "-", "black"), (7, "uniform"): ("o", "--", "white"),
          (1, "records"): ("s", "-", "black"), (7, "records"): ("s", "--", "white")}
names = {"uniform": "uniform", "records": "record-weighted"}
for i, (store, title) in enumerate((("amazon", "(a) Amazon store"), ("agent", "(b) Agent store"))):
    ax = fig.add_axes([L + i * (W + GAP), B, W, H])
    for (workers, draw), (mk, ls, fill) in styles.items():
        d = pts[(store, workers, draw)]
        xs = sorted(d)
        ax.plot(xs, [d[x] for x in xs], ls, marker=mk, color="black", mfc=fill, mew=0.6,
                label=f"{workers} worker{'s' if workers > 1 else ''}, {names[draw]}",
                lw=0.7 if draw == "uniform" else 0.5)
        ys = [d[x] for x in xs]
        lo, hi = zip(*(rng[(store, workers, draw)][x] for x in xs))
        ax.errorbar(xs, ys, yerr=[[m - a for m, a in zip(ys, lo)], [b - m for m, b in zip(ys, hi)]], fmt="none",
                    ecolor="black", elinewidth=0.5, capsize=1.6, capthick=0.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.21, 4.7)
    ax.set_ylim(15, 40000)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_yticks([100, 1000, 10000])
    ax.set_yticklabels(["100", "1,000", "10,000"])
    ax.axvline(1, color="black", lw=0.4, zorder=1)     # the model knee
    ax.set_xlabel("Offered load / model knee")
    ax.text(0.04, 0.96, title, transform=ax.transAxes, va="top", ha="left")
    if i == 0:
        ax.set_ylabel("Query p99 (ms)")
        h, labs = ax.get_legend_handles_labels()
    else:
        ax.set_yticklabels([])
fig.legend(h, labs, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.0,
           columnspacing=0.8, handletextpad=0.4, borderpad=0.3).get_frame().set_linewidth(0.4)
fig.savefig(OUT / "fig_load.pdf")
with open(OUT / "src" / "fig_load_points.txt", "w") as f:
    for k, d in sorted(pts.items()):
        for x in sorted(d):
            f.write(f"{k[0]} {k[1]} {k[2]} {x} {d[x]}\n")
print("wrote fig_load.pdf", sum(len(d) for d in pts.values()), "points")
