"""Fig. fig:width: median whole read against public width, with the single-query scan as a line.

Sources (primary records):
  load_runs/raw/knee/n7/scan_pair_summary_n7.txt  Amazon scan medians, Huddle per-width medians W 1 to 32
  load_runs/raw/agent_store/scan_pair_summary.txt        agent-store scan medians, Huddle per-width W 1 to 256
  load_runs/pad_w7.txt                          Amazon seven workers W 64 to 512; read at W 4096
  timed_runs/time/summary.txt                   Amazon one worker W 128 to 512, two-tier form
  load_runs/pad_w1.txt                          Amazon one worker read at W 4096
  load_runs/raw/agent_store/rec_summary.txt              non-private read per width
"""
import re

from style import LOAD, OUT, RES, COLUMN_IN, legend, plt


def scan_pair(path):
    """Scan service medians and Huddle per-width medians from a scan-pair summary."""
    scan, own = {}, {}
    for line in path.read_text().splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) >= 14 and f[1].isdigit() and f[0] in ("amazon", "agent"):
            scan[(f[0], int(f[1]))] = float(f[7].split("/")[0])
        m = re.match(r"(amazon|agent)/(\d+) (\d+) \| \d+ \| \d+ \| ([\d.]+)/", line)
        if m:
            own.setdefault((m[1], int(m[2])), {})[int(m[3])] = float(m[4])
    return scan, own


def pad_table(path):
    """Own-width medians per stratum and the read at the top width (stratum 'all')."""
    own, top = {}, {}
    for line in path.read_text().splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) != 7 or not f[1].isdigit():
            continue
        key = (f[0], int(f[1]))
        if f[2] == "all":
            top[key] = float(f[5].split()[0])
        else:
            own.setdefault(key, {})[int(f[2])] = float(f[4].split()[0])
    return own, top


def two_tier(path, workers):
    """medians (first process column) of the two-tier read at one worker count."""
    out, cur = {}, None
    for line in path.read_text().splitlines():
        m = re.match(r"== whole read, (\d+) worker", line)
        if m:
            cur = int(m[1])
            continue
        if line.startswith("=="):
            cur = None
        m = re.match(r"W (\d+) two-tier \| pairs \d+ \| ([\d.]+) /", line)
        if m and cur == workers:
            out[int(m[1])] = float(m[2])
    return out


def nonprivate(path):
    out = {}
    for line in path.read_text().splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) == 6 and f[1] == "np":
            out.setdefault(int(f[0]), {})[int(f[2])] = float(f[4])
    return out


scan_a, own_a = scan_pair(LOAD / "raw" / "knee" / "n7" / "scan_pair_summary_n7.txt")
scan_w, own_w = scan_pair(LOAD / "raw" / "agent_store" / "scan_pair_summary.txt")
pad6_own, pad6_top = pad_table(LOAD / "pad_w7.txt")
pad5_own, pad5_top = pad_table(LOAD / "pad_w1.txt")
tt1 = two_tier(RES / "timed_runs" / "time" / "summary.txt", 1)
npr = nonprivate(LOAD / "raw" / "agent_store" / "rec_summary.txt")

series = {
    # (store, workers): {width: median ms}
    ("amazon", 1): {**own_a[("amazon", 1)], **tt1, 4096: pad5_top[("amazon", 1)]},
    ("amazon", 7): {**own_a[("amazon", 7)],
                    **{w: v for w, v in pad6_own[("amazon", 7)].items() if 32 < w < 4096},
                    4096: pad6_top[("amazon", 7)]},
    ("agent", 1): {**own_w[("agent", 1)], 4096: pad6_top[("wc", 1)]},
    ("agent", 7): {**own_w[("agent", 7)], 4096: pad6_top[("wc", 7)]},
}
scans = {("amazon", 1): scan_a[("amazon", 1)], ("amazon", 7): scan_a[("amazon", 7)],
         ("agent", 1): scan_w[("agent", 1)], ("agent", 7): scan_w[("agent", 7)]}

fig = plt.figure(figsize=(COLUMN_IN, 1.95))
panels = [("amazon", "(a) Amazon store"), ("agent", "(b) Agent store")]
L, B, W, H, GAP = 0.105, 0.175, 0.415, 0.645, 0.04
for i, (store, title) in enumerate(panels):
    ax = fig.add_axes([L + i * (W + GAP), B, W, H])
    for workers, mk, ls, fill in ((1, "o", "-", "black"), (7, "s", "--", "white")):
        d = series[(store, workers)]
        xs = sorted(d)
        ax.plot(xs, [d[x] for x in xs], ls, marker=mk, color="black", mfc=fill, mew=0.6,
                label=f"Huddle, {workers} worker{'s' if workers > 1 else ''}")
        ax.axhline(scans[(store, workers)], color="black", lw=0.7, ls=ls if workers == 1 else ":",
                   label=f"Scan, {workers} worker{'s' if workers > 1 else ''}")
    d = npr[1]
    xs = sorted(d)
    ax.plot(xs, [d[x] for x in xs], "-.", marker="x", color="black", mew=0.6, ms=2.6,
            label="Non-private, 1 worker")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.7, 6000)
    ax.set_ylim(0.015, 800)
    ax.set_xticks([1, 8, 64, 512, 4096])
    ax.set_xticklabels(["1", "8", "64", "512", "4096"])
    ax.set_xlabel("Public width (blocks)")
    ax.text(0.97, 0.04, title, transform=ax.transAxes, va="bottom", ha="right")
    if i == 0:
        ax.set_ylabel("Median read (ms)")
        h, lab = ax.get_legend_handles_labels()
    else:
        ax.set_yticklabels([])
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.6,
           columnspacing=1.0, borderpad=0.3).get_frame().set_linewidth(0.4)
fig.savefig(OUT / "fig_width.pdf")

with open(OUT / "src" / "fig_width_points.txt", "w") as f:
    f.write("store workers width median_ms\n")
    for (s, w), d in sorted(series.items()):
        for x in sorted(d):
            f.write(f"{s} {w} {x} {d[x]:.3f}\n")
    for (s, w), v in sorted(scans.items()):
        f.write(f"{s} {w} scan {v:.3f}\n")
    for x in sorted(npr[1]):
        f.write(f"nonprivate 1 {x} {npr[1][x]:.4f}\n")
print("wrote fig_width.pdf")
