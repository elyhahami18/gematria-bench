#!/usr/bin/env python3
"""Accuracy vs string length for the three API models (DeepSeek V4.1 Flash, Qwen4 35B-A3B,
Inkling 2 Mini), lengths 1-6. Shaded bands are 95% Wilson CIs with n = 100 questions per length.
Reads results/raw/api only (no API calls). Writes results/figures/accuracy_by_length_line.png and
results/tables/accuracy_by_length_line_stats.json.
"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
RAW = os.path.join(HERE, "results", "raw", "api")
LOOPRAW = os.path.join(HERE, "results", "raw", "looped")
LOGOS = os.path.join(HERE, "assets", "logos")
FONTS = os.path.join(HERE, "assets", "fonts")
FIG = os.path.join(HERE, "results", "figures")
TAB = os.path.join(HERE, "results", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
OUT = os.path.join(FIG, "accuracy_by_length_line.png")
STATS_OUT = os.path.join(TAB, "accuracy_by_length_line_stats.json")
MAX_LEN = 6  # show string lengths 1..6 only

# key, display name, raw file, logo file, line colour, marker, marker fill
MODELS = [
    ("deepseek", "DeepSeek V4.1 Flash", "deepseek__deepseek-v4.1-flash-1214__t1.jsonl", "deepseek_icon.png",
     "#4F6BF6", "s", "#4F6BF6"),
    ("qwen", "Qwen4 35B-A3B", "qwen__qwen4-35b-a3b__t1.jsonl", "qwen_icon.png",
     "#7C3AED", "D", "#FFFFFF"),
    ("inkling", "Inkling 2 Mini", "thinkingmachines__inkling-2-mini__t1.jsonl", "thinkingmachines_wordmark.png",
     "#B08CF0", "^", "#FFFFFF"),
]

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


def load_logo(path):
    im = Image.open(path).convert("RGBA")
    a = np.array(im)
    if a[..., 3].min() == 255:
        a[..., 3] = np.clip((255 - a[..., :3].min(axis=2).astype(int)) * 3, 0, 255).astype(np.uint8)
    ys, xs = np.where(a[..., 3] > 20)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def place_logo(fig, cx_fig, cy_fig, path, max_h_px, max_w_px):
    a = load_logo(path)
    h, w = a.shape[:2]
    scale = min(max_h_px / h, max_w_px / w)
    new = Image.fromarray(a).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    oi = OffsetImage(np.asarray(new).astype(float) / 255.0, zoom=72.0 / fig.dpi)
    ab = AnnotationBbox(oi, (cx_fig, cy_fig), xycoords=fig.transFigure, frameon=False,
                        box_alignment=(0.5, 0.5), pad=0)
    ab.set_zorder(8)
    fig.add_artist(ab)
    return new.size


def by_length():
    out = {}
    for key, name, f, *_ in MODELS:
        rows = [json.loads(l) for l in open(os.path.join(RAW, f))]
        assert len(rows) == 1000 and len({r["id"] for r in rows}) == 1000
        res = []
        for L in range(1, MAX_LEN + 1):
            rr = [r for r in rows if int(r["length"]) == L]
            assert len(rr) == 100, (f, L, len(rr))
            k = sum(bool(r["correct"]) for r in rr)
            lo, hi = wilson(k, 100)
            res.append(dict(length=L, correct=k, acc=k, lo=lo, hi=hi))
        out[key] = res
    return out


def main():
    F = FONTS
    reg = fm.FontProperties(fname=os.path.join(F, "Inter-Regular.ttf"))
    med = fm.FontProperties(fname=os.path.join(F, "Inter-Medium.ttf"))
    semi = fm.FontProperties(fname=os.path.join(F, "Inter-SemiBold.ttf"))
    bold = fm.FontProperties(fname=os.path.join(F, "Inter-Bold.ttf"))

    D = by_length()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": SUB,
                         "axes.edgecolor": "#C9CCDD"})
    dpi = 200
    fig = plt.figure(figsize=(9.0, 6.5), dpi=dpi)  # 1800 x 1300 px, same as the bar chart
    fig.patch.set_facecolor(BG)
    left = 0.08
    ax = fig.add_axes([left, 0.115, 0.895, 0.735])
    ax.set_facecolor(BG)

    xs = np.arange(1, MAX_LEN + 1)
    MS = {"o": 8.0, "s": 7.5, "D": 7.5, "^": 8.5}
    # Small horizontal offsets so markers that land on the same value (e.g. 100% at length 1,
    # 0% at lengths 6-10) stay visible. Lines use the same offsets.
    # three series: symmetric -d / 0 / +d, spread a little wider than the four-series spacing
    DODGE = {"deepseek": -0.16, "qwen": 0.0, "inkling": 0.16}
    # bands first (light), then lines, then markers
    for key, name, f, logo, col, mk, mfc in MODELS:
        lo = np.array([d["lo"] for d in D[key]]); hi = np.array([d["hi"] for d in D[key]])
        ax.fill_between(xs + DODGE[key], lo, hi, color=col, alpha=0.10, linewidth=0, zorder=2)
    handles = []
    for key, name, f, logo, col, mk, mfc in MODELS:
        acc = np.array([d["acc"] for d in D[key]], float)
        (ln,) = ax.plot(xs + DODGE[key], acc, color=col, linewidth=2.8, solid_capstyle="round", zorder=4)
        ax.plot(xs + DODGE[key], acc, linestyle="none", marker=mk, markersize=MS[mk],
                markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=2.2, zorder=5)
        handles.append((key, name, logo, col, mk, mfc))

    ax.set_xlim(1 - 0.3, MAX_LEN + 0.3)  # ticks 1..6, small margin so edge markers are not clipped
    ax.set_ylim(-3.2, 106)  # room below 0 so markers sitting at 0% are not cut off
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in xs], fontsize=12, fontproperties=reg)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([str(v) for v in range(0, 101, 20)], fontsize=11.5, fontproperties=reg)
    ax.set_xlabel("String length (letters)", fontsize=13, labelpad=9, fontproperties=med)
    ax.set_ylabel("Accuracy", fontsize=13, labelpad=10, fontproperties=med)
    ax.yaxis.grid(True, color=GRID, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color="#B9BDD1", linewidth=1.0, zorder=1)  # baseline at 0%, markers at 0 sit on it
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=6)

    # subtle annotation over the flat zero region
    # right-aligned so the longer three-model wording ends inside the axes (at about x = 6.2)
    # placed in the empty area above DeepSeek's shaded band; thin leader drops to the zero cluster at length 6
    # shorter wording (same phrasing as the original four-model note) so it fits, centred, above the
    # length-6 zero cluster without running past the right edge of the axes
    ax.annotate("All three models: 0% at lengths 6–10", xy=(6.0, 2.6), xytext=(5.35, 17),
                ha="center", va="bottom", fontsize=11.5, fontproperties=med, color=SUB,
                arrowprops=dict(arrowstyle="-", color="#B9BDD1", linewidth=1.0,
                                shrinkA=4, shrinkB=6), zorder=3)

    # legend with provider logos, upper right (empty region)
    fig.canvas.draw()
    W, H = fig.bbox.width, fig.bbox.height
    lx0, lx1 = 0.665, 0.955   # legend box in figure coords
    ly_top = 0.815
    row_h = 0.052
    ly_bot = ly_top - row_h * len(handles) - 0.012
    from matplotlib.patches import FancyBboxPatch
    fig.patches.append(FancyBboxPatch((lx0, ly_bot), lx1 - lx0, ly_top - ly_bot,
                                      boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor="white",
                                      edgecolor="#E3E5F0", linewidth=1.2, zorder=6))
    for i, (key, name, logo, col, mk, mfc) in enumerate(handles):
        cy = ly_top - 0.012 - row_h * (i + 0.5) + 0.004
        # line sample + marker
        x_a, x_b = lx0 + 0.018, lx0 + 0.062
        fig.lines.append(plt.Line2D([x_a, x_b], [cy, cy], transform=fig.transFigure, color=col,
                                    linewidth=2.8, solid_capstyle="round", zorder=7))
        fig.lines.append(plt.Line2D([(x_a + x_b) / 2], [cy], transform=fig.transFigure, linestyle="none",
                                    marker=mk, markersize=MS[mk], markerfacecolor=mfc,
                                    markeredgecolor=col, markeredgewidth=2.2, zorder=8))
        # logo
        logo_cx = lx0 + 0.092
        if key == "inkling":
            place_logo(fig, logo_cx, cy, os.path.join(LOGOS, logo), max_h_px=30, max_w_px=62)
        else:
            place_logo(fig, logo_cx, cy, os.path.join(LOGOS, logo), max_h_px=40, max_w_px=44)
        fig.text(lx0 + 0.122, cy, name, ha="left", va="center", fontsize=12.5,
                 fontproperties=semi, color=INK, zorder=7)

    fig.text(left, 0.955, "Gematria-Bench (no CoT): Accuracy vs String Length", fontsize=22,
             fontproperties=bold, ha="left", va="top", color=INK)
    fig.text(left, 0.903, "100 questions per length",
             fontsize=12.5, fontproperties=reg, ha="left", va="top", color=SUB)

    fig.savefig(OUT, dpi=dpi, facecolor=BG)
    print("saved", OUT)
    for key, name, *_ in MODELS:
        print(name, [(d["length"], d["correct"], round(d["lo"], 1), round(d["hi"], 1)) for d in D[key]])
    json.dump({m[1]: D[m[0]] for m in MODELS}, open(STATS_OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
