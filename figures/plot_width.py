"""Fig. 2: median whole read against public width, with the single-query scan as a line.

Each point is the median over the replicates in data/rep<r>/ (five, except the one-worker two-tier reads, which ran
once):
  scan_amazon.txt    Amazon scan medians and Huddle per-width medians, W 1 to 32
  scan_agent.txt     agent-store scan medians and Huddle per-width medians, W 1 to 256
  padded_stores.txt  Amazon seven workers W 64 to 512; agent-store read at W 4096
  two_tier.txt       Amazon one worker W 128 to 512, two-tier form (rep1)
  padded_amazon.txt  Amazon read at W 4096, one and seven workers
  nonprivate.txt     non-private read per width, one worker
"""
import re
from statistics import median

from style import OUT, RES, COLUMN_IN, legend, plt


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
    """Medians (first process column) of the two-tier read at one worker count."""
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
        m = re.match(r"mode=np W=(\d+) queries=\d+ median_ms=([\d.]+)", line)
        if m:
            out[int(m[1])] = float(m[2])
    return out


def med(dicts):
    """Key-wise median over replicates; every replicate must hold the same keys."""
    assert dicts[0] and all(d.keys() == dicts[0].keys() for d in dicts)
    return {k: med([d[k] for d in dicts]) if isinstance(dicts[0][k], dict) else median(d[k] for d in dicts)
            for k in dicts[0]}


def over_reps(parse, name):
    outs = [parse(RES / f"rep{r}" / name) for r in range(1, 6)]
    if isinstance(outs[0], tuple):
        return tuple(med([o[i] for o in outs]) for i in range(len(outs[0])))
    return med(outs)


scan_a, own_a = over_reps(scan_pair, "scan_amazon.txt")
scan_w, own_w = over_reps(scan_pair, "scan_agent.txt")
pad6_own, pad6_top = over_reps(pad_table, "padded_stores.txt")
pad5_own, pad5_top = over_reps(pad_table, "padded_amazon.txt")
tt1 = two_tier(RES / "rep1" / "two_tier.txt", 1)
assert sorted(tt1) == [128, 256, 512]
npr = over_reps(nonprivate, "nonprivate.txt")

series = {
    # (store, workers): {width: median ms}
    ("amazon", 1): {**own_a[("amazon", 1)], **tt1, 4096: pad5_top[("amazon", 1)]},
    ("amazon", 7): {**own_a[("amazon", 7)],
                    **{w: v for w, v in pad6_own[("amazon", 7)].items() if 32 < w < 4096},
                    4096: pad5_top[("amazon", 7)]},
    ("agent", 1): {**own_w[("agent", 1)], 4096: pad6_top[("agent", 1)]},
    ("agent", 7): {**own_w[("agent", 7)], 4096: pad6_top[("agent", 7)]},
}
scans = {("amazon", 1): scan_a[("amazon", 1)], ("amazon", 7): scan_a[("amazon", 7)],
         ("agent", 1): scan_w[("agent", 1)], ("agent", 7): scan_w[("agent", 7)]}

def runs(xs):
    """Split sorted widths where the next power of two is missing."""
    out = [[xs[0]]]
    for a, b in zip(xs, xs[1:]):
        if b > 2 * a:
            out.append([])
        out[-1].append(b)
    return out


assert max(scans.values()) < 1500
fig = plt.figure(figsize=(COLUMN_IN, 1.78))
panels = [("amazon", "(a) Amazon store"), ("agent", "(b) Agent store")]
L, B, W, H, GAP = 0.15, 0.2, 0.393, 0.555, 0.035
for i, (store, title) in enumerate(panels):
    ax = fig.add_axes([L + i * (W + GAP), B, W, H])
    for workers, mk, ls, fill in ((1, "o", "-", "black"), (7, "s", "--", "white")):
        d = series[(store, workers)]
        xs = sorted(d)
        for j, seg in enumerate(runs(xs)):   # no line across widths that were not measured
            ax.plot(seg, [d[x] for x in seg], ls, marker=mk, color="black", mfc=fill, mew=0.6,
                    label=f"Huddle, {workers} worker{'s' if workers > 1 else ''}" if j == 0 else None)
        ax.axhline(scans[(store, workers)], color="black", lw=0.7, ls=ls if workers == 1 else ":",
                   label=f"Scan, {workers} worker{'s' if workers > 1 else ''}")
    d = npr
    xs = sorted(d)
    ax.plot(xs, [d[x] for x in xs], "-.", marker="x", color="black", mew=0.6, ms=2.6,
            label="Non-private")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.7, 6000)
    ax.set_ylim(0.006, 1500)
    ax.set_xticks([1, 8, 64, 512, 4096])
    ax.set_xticklabels(["1", "8", "64", "512", "4096"])
    ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Public width (blocks)")
    ax.text(0.97, 0.04, title, transform=ax.transAxes, va="bottom", ha="right")
    if i == 0:
        ax.set_ylabel("Median read (ms)")
        h, lab = ax.get_legend_handles_labels()
    else:
        ax.set_yticklabels([])
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
           columnspacing=0.8, handletextpad=0.4, borderpad=0.3).get_frame().set_linewidth(0.4)
fig.savefig(OUT / "fig_width.pdf")

with open(OUT / "src" / "fig_width_points.txt", "w") as f:
    f.write("store workers width median_ms\n")
    for (s, w), d in sorted(series.items()):
        for x in sorted(d):
            f.write(f"{s} {w} {x} {d[x]:.3f}\n")
    for (s, w), v in sorted(scans.items()):
        f.write(f"{s} {w} scan {v:.3f}\n")
    for x in sorted(npr):
        f.write(f"nonprivate 1 {x} {npr[x]:.4f}\n")
print("wrote fig_width.pdf")
