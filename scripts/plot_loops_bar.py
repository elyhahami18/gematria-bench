#!/usr/bin/env python3
"""Loop-count bar chart: TML-d24-varloop-research at 5, 4, 3, 2, 1 loops, left to right (fixed order).
Same style as plot_overall_bar.py. Reads results/raw/looped/single_N{1..5}.jsonl only.
Writes results/figures/loops_accuracy_bar.png and results/tables/loops_accuracy_bar_stats.json.
"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
RAW = os.path.join(HERE, "results", "raw", "api")
LOOPRAW = os.path.join(HERE, "results", "raw", "looped")
LOGOS = os.path.join(HERE, "assets", "logos")
FONTS = os.path.join(HERE, "assets", "fonts")
FIG = os.path.join(HERE, "results", "figures")
TAB = os.path.join(HERE, "results", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
OUT = os.path.join(FIG, "loops_accuracy_bar.png")
STATS_OUT = os.path.join(TAB, "loops_accuracy_bar_stats.json")

LOOPS = [5, 4, 3, 2, 1]  # left to right, exactly this order
LABELS = {5: "5 loops", 4: "4 loops", 3: "3 loops (default)", 2: "2 loops", 1: "1 loop"}
COL = "#C6B4F5"  # v5 loop-bar top colour

INK = "#151A33"
SUB = "#6B7088"
GRID = "#E3E5F0"
BG = "#FFFFFF"


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def load():
    out, ref = {}, None
    for n in LOOPS:
        f = os.path.join(LOOPRAW, f"single_N{n}.jsonl")
        rows = [json.loads(l) for l in open(f)]
        ids = [r["id"] for r in rows]
        assert len(rows) == 1000 and len(set(ids)) == 1000, f"{f}: expected 1000 unique questions"
        assert all(r["N"] == n for r in rows), f"{f}: N field mismatch"
        idset = sorted(ids)
        if ref is None:
            ref = idset
        assert idset == ref, "question sets differ"
        out[n] = rows
    return out


def stats(data):
    out = {}
    for n, rows in data.items():
        k = sum(bool(r["correct"]) for r in rows)
        m = len(rows)
        out[n] = dict(correct=k, n=m, acc=100 * k / m, wilson=wilson(k, m),
                      by_len=[sum(bool(r["correct"]) for r in rows if r["length"] == L) for L in range(1, 11)])
    return out


def load_logo(path):
    im = Image.open(path).convert("RGBA")
    a = np.array(im)
    if a[..., 3].min() == 255:
        a[..., 3] = np.clip((255 - a[..., :3].min(axis=2).astype(int)) * 3, 0, 255).astype(np.uint8)
    ys, xs = np.where(a[..., 3] > 20)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def place_logo(fig, x_fig, cy_fig, path, max_h_px, max_w_px, align_right=False):
    a = load_logo(path)
    h, w = a.shape[:2]
    scale = min(max_h_px / h, max_w_px / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    new = Image.fromarray(a).resize((nw, nh), Image.LANCZOS)
    oi = OffsetImage(np.asarray(new).astype(float) / 255.0, zoom=72.0 / fig.dpi)
    ab = AnnotationBbox(oi, (x_fig, cy_fig), xycoords=fig.transFigure, frameon=False,
                        box_alignment=(1.0 if align_right else 0.5, 0.5), pad=0)
    fig.add_artist(ab)
    return nw, nh


def main():
    from matplotlib import font_manager as fm
    F = FONTS
    reg = fm.FontProperties(fname=os.path.join(F, "Inter-Regular.ttf"))
    med = fm.FontProperties(fname=os.path.join(F, "Inter-Medium.ttf"))
    semi = fm.FontProperties(fname=os.path.join(F, "Inter-SemiBold.ttf"))
    bold = fm.FontProperties(fname=os.path.join(F, "Inter-Bold.ttf"))

    S = stats(load())

    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": SUB,
                         "axes.edgecolor": "#C9CCDD"})
    dpi = 200
    fig = plt.figure(figsize=(9.0, 6.5), dpi=dpi)  # 1800 x 1300 px
    fig.patch.set_facecolor(BG)
    left, bottom, width, height = 0.075, 0.175, 0.905, 0.680
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_facecolor(BG)

    n = len(LOOPS)
    xs = np.arange(n)
    w = 0.62
    ymax = 15
    matplotlib.rcParams["hatch.linewidth"] = 0.9
    for i, N in enumerate(LOOPS):
        s = S[N]
        acc = s["acc"]; lo, hi = s["wilson"]
        top = np.array(to_rgb(COL)); bot = np.array(to_rgb("#E4E7FD"))
        t = np.linspace(0, 1, 512)[:, None] ** 0.85
        cmap = LinearSegmentedColormap.from_list("g", bot * (1 - t) + top * t)
        im = ax.imshow(np.linspace(0, 1, 512).reshape(-1, 1), extent=(xs[i] - w / 2, xs[i] + w / 2, 0, acc),
                       origin="lower", aspect="auto", cmap=cmap, zorder=2, interpolation="bicubic")
        r = 0.03
        patch = FancyBboxPatch((xs[i] - w / 2 + r, -3.0 + r), w - 2 * r, acc + 3.0 - 2 * r,
                               boxstyle=f"round,pad={r},rounding_size={r}",
                               transform=ax.transData, facecolor="none", edgecolor="none")
        ax.add_patch(patch)
        im.set_clip_path(patch)
        hp = FancyBboxPatch((xs[i] - w / 2 + r, -3.0 + r), w - 2 * r, acc + 3.0 - 2 * r,
                            boxstyle=f"round,pad={r},rounding_size={r}", transform=ax.transData,
                            facecolor="none", edgecolor=(1, 1, 1, 0.85), hatch="///", linewidth=0, zorder=3)
        ax.add_patch(hp)
        hp.set_clip_path(patch)
        ax.errorbar(xs[i], acc, yerr=[[acc - lo], [hi - acc]], fmt="none", ecolor="#1B2145",
                    elinewidth=1.5, capsize=6.5, capthick=1.5, zorder=5)
        ax.text(xs[i], hi + 0.3, f"{acc:.1f}%", ha="center", va="bottom", fontsize=16,
                fontproperties=bold, color=INK, zorder=6)

    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, 5))
    ax.set_yticklabels([f"{v}" for v in range(0, ymax + 1, 5)], fontsize=11.5, fontproperties=reg)
    ax.set_ylabel("Accuracy", fontsize=13, labelpad=10, fontproperties=med)
    ax.yaxis.grid(True, color=GRID, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#B9BDD1")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([])

    fig.canvas.draw()
    for i, N in enumerate(LOOPS):
        cx = ax.transData.transform((xs[i], 0))[0] / fig.bbox.width
        fig.text(cx, 0.118, LABELS[N], ha="center", va="center", fontsize=13, fontproperties=semi, color=INK)
    fig.text((left + left + width) / 2, 0.058, "Number of loops", ha="center", va="center",
             fontsize=13, fontproperties=med, color=INK)

    fig.text(left, 0.955, "Gematria-Bench Accuracy (no CoT): Loop Count", fontsize=22,
             fontproperties=bold, ha="left", va="top", color=INK)
    fig.text(left, 0.903, "TML-d24-varloop-research \u00b7 Averaged over 1000 questions", fontsize=12.5,
             fontproperties=reg, ha="left", va="top", color=SUB)
    place_logo(fig, left + width, 0.893, os.path.join(LOGOS, "thinkingmachines_wordmark.png"),
               max_h_px=70, max_w_px=200, align_right=True)

    fig.savefig(OUT, dpi=dpi, facecolor=BG)
    print("saved", OUT)
    for N in LOOPS:
        s = S[N]
        print(f"{LABELS[N]:20s} {s['correct']}/{s['n']} = {s['acc']:.1f}%  Wilson [{s['wilson'][0]:.2f}, {s['wilson'][1]:.2f}]  by length {s['by_len']}")
    json.dump({LABELS[N]: S[N] for N in LOOPS}, open(STATS_OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
