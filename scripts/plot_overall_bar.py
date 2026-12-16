#!/usr/bin/env python3
"""Overall-accuracy bar chart: DeepSeek V4.1 Flash, Qwen4 35B-A3B, and the variable-loop model
TML-d24-varloop at 3 (default), 2 and 1 loops, sorted by accuracy (highest first).
Overall accuracy over all 1000 questions with 95% Wilson error bars; y axis 0-40.
Reads results/raw/ only (no API calls). Writes results/figures/overall_accuracy_bar.png and
results/tables/overall_accuracy_bar_stats.json.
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
OUT = os.path.join(FIG, "overall_accuracy_bar.png")
STATS_OUT = os.path.join(TAB, "overall_accuracy_bar_stats.json")

MODELS = [
    # key, display name, provider line, raw file, logo file, bar top colour
    ("deepseek", "DeepSeek V4.1 Flash", "DeepSeek AI", "deepseek__deepseek-v4.1-flash-1214__t1.jsonl", "deepseek_icon.png", "#546AF5"),
    ("qwen", "Qwen4 35B-A3B", "Alibaba Qwen", "qwen__qwen4-35b-a3b__t1.jsonl", "qwen_icon.png", "#7B86F0"),
    # cluster loop-count sweep (bs=1), placed to the right of Inkling 2 Mini in this order
    ("loop3", "TML-d24-varloop (3 loops, default)", "Thinking Machines", "single_N3.jsonl", "thinkingmachines_wordmark.png", "#C6B4F5"),
    ("loop2", "TML-d24-varloop (2 loops)", "Thinking Machines", "single_N2.jsonl", "thinkingmachines_wordmark.png", "#C6B4F5"),
    ("loop1", "TML-d24-varloop (1 loop)", "Thinking Machines", "single_N1.jsonl", "thinkingmachines_wordmark.png", "#C6B4F5"),
]
LOOP_KEYS = {"loop1", "loop2", "loop3"}
NAME_LINES = {
    "deepseek": ("DeepSeek", "V4.1 Flash"),
    "qwen": ("Qwen4", "35B-A3B"),
    "loop3": ("TML-d24-varloop", "(3 loops, default)"),
    "loop2": ("TML-d24-varloop", "(2 loops)"),
    "loop1": ("TML-d24-varloop", "(1 loop)"),
}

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
    data = {}
    for key, *_rest in MODELS:
        f = [m for m in MODELS if m[0] == key][0][3]
        d = LOOPRAW if key in LOOP_KEYS else RAW
        rows = [json.loads(l) for l in open(os.path.join(d, f))]
        ids = [r["id"] for r in rows]
        assert len(rows) == 1000 and len(set(ids)) == 1000, f"{f}: expected 1000 unique questions"
        data[key] = {r["id"]: (int(r["length"]), bool(r["correct"])) for r in rows}
    return data


def stats(data, B=20000, seed=0):
    ref = next(iter(data))
    ids = sorted(data[ref])
    for k in data:
        assert sorted(data[k]) == ids, "question sets differ"
    L = np.array([data[ref][i][0] for i in ids])
    rng = np.random.default_rng(seed)
    strata = [np.where(L == l)[0] for l in range(1, 11)]
    out = {}
    for key in data:
        y = np.array([data[key][i][1] for i in ids], float)
        k, n = int(y.sum()), len(y)
        boot = np.zeros(B)
        for idx in strata:  # resample questions within each length (100 per length)
            boot += rng.binomial(len(idx), y[idx].mean(), B)
        boot = 100 * boot / n
        out[key] = dict(correct=k, n=n, acc=100 * k / n, wilson=wilson(k, n),
                        strat_boot=(float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
                        by_len=[int(y[idx].sum()) for idx in strata])
    return out



def load_logo(path):
    """Load a logo as RGBA, make an opaque white background transparent, and trim."""
    im = Image.open(path).convert("RGBA")
    a = np.array(im)
    if a[..., 3].min() == 255:
        a[..., 3] = np.clip((255 - a[..., :3].min(axis=2).astype(int)) * 3, 0, 255).astype(np.uint8)
    alpha = a[..., 3]
    ys, xs = np.where(alpha > 20)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def place_logo(fig, cx_fig, cy_fig, path, max_h_px, max_w_px):
    """Place a logo centred at (cx_fig, cy_fig) in figure coordinates.

    OffsetImage draws the image at zoom * (its pixel size) * (fig.dpi / 72) display pixels,
    so zoom = 72 / fig.dpi gives a 1:1 pixel rendering. We pre-resize with Lanczos so the
    logo lands at exactly the requested pixel size.
    """
    a = load_logo(path)
    h, w = a.shape[:2]
    scale = min(max_h_px / h, max_w_px / w)
    new = Image.fromarray(a).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    oi = OffsetImage(np.asarray(new).astype(float) / 255.0, zoom=72.0 / fig.dpi)
    ab = AnnotationBbox(oi, (cx_fig, cy_fig), xycoords=fig.transFigure, frameon=False,
                        box_alignment=(0.5, 0.5), pad=0)
    fig.add_artist(ab)
    return new.size


def main():
    from matplotlib import font_manager as fm
    F = FONTS
    reg = fm.FontProperties(fname=os.path.join(F, "Inter-Regular.ttf"))
    med = fm.FontProperties(fname=os.path.join(F, "Inter-Medium.ttf"))
    semi = fm.FontProperties(fname=os.path.join(F, "Inter-SemiBold.ttf"))
    bold = fm.FontProperties(fname=os.path.join(F, "Inter-Bold.ttf"))

    data = load()
    S = stats(data)
    order = sorted(MODELS, key=lambda m: -S[m[0]]["acc"])  # v4: all bars by accuracy, highest first

    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": SUB,
                         "axes.edgecolor": "#C9CCDD"})
    dpi = 200
    fig = plt.figure(figsize=(9.0, 6.5), dpi=dpi)  # 1800 x 1300 px
    fig.patch.set_facecolor(BG)
    left, bottom, width, height = 0.075, 0.215, 0.905, 0.640  # v5: top 0.870 -> 0.855, more room under subtitle
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_facecolor(BG)

    n = len(order)
    xs = np.arange(n)
    w = 0.62
    ymax = 40
    for i, (key, name, prov, f, logo, col) in enumerate(order):
        s = S[key]
        acc = s["acc"]; lo, hi = s["wilson"]
        top = np.array(to_rgb(col)); bot = np.array(to_rgb("#E4E7FD"))
        t = np.linspace(0, 1, 512)[:, None] ** 0.85
        cmap = LinearSegmentedColormap.from_list("g", bot * (1 - t) + top * t)
        im = ax.imshow(np.linspace(0, 1, 512).reshape(-1, 1), extent=(xs[i] - w / 2, xs[i] + w / 2, 0, acc),
                       origin="lower", aspect="auto", cmap=cmap, zorder=2, interpolation="bicubic")
        # rounded top corners only (the rounded rect extends below the axis, which clips it)
        r = 0.03
        patch = FancyBboxPatch((xs[i] - w / 2 + r, -3.0 + r), w - 2 * r, acc + 3.0 - 2 * r,
                               boxstyle=f"round,pad={r},rounding_size={r}",
                               transform=ax.transData, facecolor="none", edgecolor="none")
        ax.add_patch(patch)
        im.set_clip_path(patch)
        if key in LOOP_KEYS:  # light diagonal hatch marks the loop variants
            matplotlib.rcParams["hatch.linewidth"] = 0.9
            hp = FancyBboxPatch((xs[i] - w / 2 + r, -3.0 + r), w - 2 * r, acc + 3.0 - 2 * r,
                                boxstyle=f"round,pad={r},rounding_size={r}", transform=ax.transData,
                                facecolor="none", edgecolor=(1, 1, 1, 0.85), hatch="///", linewidth=0, zorder=3)
            ax.add_patch(hp)
            hp.set_clip_path(patch)
        ax.errorbar(xs[i], acc, yerr=[[acc - lo], [hi - acc]], fmt="none", ecolor="#1B2145",
                    elinewidth=1.5, capsize=6.5, capthick=1.5, zorder=5)
        ax.text(xs[i], hi + 0.8, f"{acc:.1f}%", ha="center", va="bottom", fontsize=16,
                fontproperties=bold, color=INK, zorder=6)

    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, 10))
    ax.set_yticklabels([f"{v}" for v in range(0, ymax + 1, 10)], fontsize=11.5, fontproperties=reg)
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

    # logos + labels under each bar, in figure coordinates
    fig.canvas.draw()
    for i, (key, name, prov, f, logo, col) in enumerate(order):
        cx = ax.transData.transform((xs[i], 0))[0] / fig.bbox.width
        if key == "inkling" or key in LOOP_KEYS:  # wordmark only: match the icons by visual weight
            size = place_logo(fig, cx, 0.148, os.path.join(LOGOS, logo), max_h_px=62, max_w_px=180)
        else:
            size = place_logo(fig, cx, 0.148, os.path.join(LOGOS, logo), max_h_px=84, max_w_px=110)
        # two-line names so six labels fit without overlapping
        l1, l2 = NAME_LINES[key]
        fig.text(cx, 0.098, l1, ha="center", va="center", fontsize=12, fontproperties=semi, color=INK)
        fig.text(cx, 0.073, l2, ha="center", va="center", fontsize=12, fontproperties=semi, color=INK)
        fig.text(cx, 0.042, prov, ha="center", va="center", fontsize=10.5, fontproperties=reg, color=SUB)

    fig.text(left, 0.955, "Gematria-Bench Accuracy (no CoT)", fontsize=22,
             fontproperties=bold, ha="left", va="top", color=INK)
    fig.text(left, 0.903, "Averaged over 1000 questions", fontsize=12.5, fontproperties=reg, ha="left", va="top", color=SUB)
    fig.savefig(OUT, dpi=dpi, facecolor=BG)
    print("saved", OUT)
    for m in order:
        s = S[m[0]]
        print(f"{m[1]:22s} {s['correct']}/{s['n']} = {s['acc']:.1f}%  Wilson [{s['wilson'][0]:.2f}, {s['wilson'][1]:.2f}]"
              f"  length-stratified bootstrap [{s['strat_boot'][0]:.2f}, {s['strat_boot'][1]:.2f}]  by length {s['by_len']}")
    json.dump({m[1]: S[m[0]] for m in order}, open(STATS_OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
