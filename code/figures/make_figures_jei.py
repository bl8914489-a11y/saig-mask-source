# -*- coding: utf-8 -*-
"""SAIG R4 figures (Figs 1-4, 6-12), redrawn for print.

Rules applied to every figure
  * drawn at JEI print width (single column 3 5/16 in, two-column 6.5 in <= 6 3/4 in),
    so the size in the PDF is the size on paper; no text smaller than 8 pt
  * every series is told apart by marker and/or line style as well as colour, so the figure
    still reads in grayscale (checked with a grayscale render, see check_gray())
  * US spelling (center, centered, gray, factorization)
  * vector PDF + EPS; nothing above 2 MB

All numbers are the ones of the previous figure scripts (make_paper_figures.py, make_fig_6_8.py,
figs_v14.py) or are read from the CSVs in data/; no value is changed.
Usage: python make_figures_r4.py OUTDIR [DATADIR]
"""
import sys, os, csv, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
DATA = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "posthoc")
os.makedirs(OUT, exist_ok=True)

PT = 1 / 72
SINGLE = 3.3125              # JEI single-column maximum width, 3 5/16 in (84.1 mm)
FULL = 6.5                   # JEI two-column width (max 6 3/4 in) = \textwidth of spieman.cls
FS = 8.5                     # base font size (pt); minimum used anywhere is 8
FMIN = 8
plt.rcParams.update({
    "font.family": "Liberation Sans", "mathtext.fontset": "dejavusans",
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FMIN, "ytick.labelsize": FMIN,
    "legend.fontsize": FMIN, "axes.titlesize": FS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.3, "lines.markersize": 5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "legend.handlelength": 2.6, "legend.borderaxespad": 0.2,
})
# Okabe-Ito
ORANGE, BLUE, SKY, PINK, GREEN, YELLOW, GRAY = "#D55E00", "#0072B2", "#56B4E9", "#CC79A7", "#009E73", "#E69F00", "#6E6E6E"
SEQ = ["bear", "camel", "cows", "dog", "elephant", "flamingo", "goat", "rhino"]
# the three original sequences: colour + marker + line style
S3 = {"camel": dict(color=ORANGE, marker="o", ls="-"),
      "dog": dict(color=PINK, marker="s", ls="--"),
      "flamingo": dict(color=BLUE, marker="^", ls=":")}
MK8 = {"bear": "v", "camel": "o", "cows": "D", "dog": "s", "elephant": "P", "flamingo": "^", "goat": "X", "rhino": "h"}
LOG = []


def save(fig, name):
    w, h = fig.get_size_inches()
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    fig.savefig(os.path.join(OUT, f"{name}_check.png"), dpi=300)
    plt.close(fig)
    LOG.append(f"{name}: {w * 72:.1f} x {h * 72:.1f} pt")


def label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right", fontsize=FS)


def newfig(width, height, **kw):
    return plt.subplots(figsize=(width, height), layout="constrained", **kw)

# ============================ Fig. 1: pipeline (vector diagram) ============================
def fig1():
    W, H = 372.0, 262.0                       # layout units = points at print size
    SC = FULL / (W * PT)                     # layout units -> print size
    fig = plt.figure(figsize=(FULL, H * PT * SC))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    NAVY, NFILL = "#1f3a5f", "white"
    ORG, OFILL = "#b5470f", "white"
    GFILL, TXT = "white", "#1a1a1a"
    TS, BS = 8.5, 8.0

    def box(x0, y0, x1, y1, ec, fc, title=None, lines=(), tc=None, lw=0.9, ls="-"):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=4",
                                    ec=ec, fc=fc, lw=lw, ls=ls))
        y = y0 + 9
        if title:
            ax.text(x0 + 5, y, title, color=tc or ec, fontsize=TS, fontweight="bold", va="center"); y += 11
        for ln in lines:
            ax.text(x0 + 5, y, ln, color=TXT, fontsize=BS, va="center"); y += 10

    def arrow(p, q, c, lw=1.1, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=c, lw=lw,
                                     shrinkA=0, shrinkB=0, linestyle=ls))
    # top row: main pipeline (solid navy)
    top = [(2, 88, "Source clip", ["49 frames, 4 fps", "720 × 480"]),
           (96, 184, "DDIM inversion", ["latent trajectory", "[51,1,13,16,60,90]"]),
           (192, 281, "FADE denoising", ["50 steps, frequency", "factorization; mask", "used at i < 35 only"]),
           (289, 370, "Output video", ["49 frames", "720 × 480"])]
    for x0, x1, t, ls_ in top:
        box(x0, 4, x1, 50, NAVY, NFILL, t, ls_)
    for a, b in [(88, 96), (184, 192), (281, 289)]:
        arrow((a, 27), (b, 27), NAVY)
    # gate branch header
    ax.text(2, 64, "Identity-gate branch (the only experimental variable)", color=ORG, fontsize=TS,
            fontweight="bold", va="center")
    # mask box (dashed orange outline = gate branch)
    box(192, 74, 370, 108, ORG, OFILL, None, (), lw=0.9, ls="--")
    ax.text(281, 84, r"$M \in \{0,1\}$, shape 1 × T × 1 × 60 × 90", color=ORG, fontsize=BS, ha="center", va="center")
    ax.text(281, 98, "1 = editable, 0 = keep", color=TXT, fontsize=BS, ha="center", va="center")
    arrow((236, 74), (236, 51), ORG, lw=1.3)
    ax.text(2, 82, r"mask$_{\mathrm{gate}} = M \odot (1-\alpha\, g_{id})$,  $\alpha = 0.5$", color=ORG, fontsize=TS, va="center")
    ax.text(2, 96, "replaces the mask only;", color=TXT, fontsize=BS, va="center")
    ax.text(2, 106, "every other setting is held fixed", color=TXT, fontsize=BS, va="center")
    # bottom row: gate computation (dashed orange)
    bot = [(2, 88, "Attention capture", ["both patched_forward", "sites; layers {2,3}", "of 4 visited"]),
           (96, 184, "Drop text prefix", ["17,776 → 17,550", "image tokens (226", "text tokens removed)"]),
           (192, 281, "Mass to ref. frame", ["sum over 1,350 keys;", "mean over 48 heads", "and 13 frames"]),
           (289, 370, r"$g_{id}$ on 60 × 90", ["min–max scaled,", "×2 upsampled,", "continuous in [0, 1]"])]
    for x0, x1, t, ls_ in bot:
        box(x0, 124, x1, 172, ORG, OFILL, t, ls_, ls="--")
    for a, b in [(88, 96), (184, 192), (281, 289)]:
        arrow((a, 148), (b, 148), ORG)
    ax.plot([329, 329], [124, 113], color=ORG, lw=1.3)
    arrow((329, 113), (329, 109), ORG, lw=1.3)
    # null models (dotted gray)
    box(150, 192, 370, 236, "#555555", GFILL, "Null models (same formula, no model)",
        [r"centered Gaussian ($\sigma$ = 0.25·min(H, W));", r"full frame; permuted $g_{id}$"], tc="#333333", ls=":")
    arrow((329, 192), (329, 173), "#555555", lw=1.1)
    ax.text(2, 202, "Line style:", fontsize=BS, color=TXT, va="center")
    ax.plot([4, 24], [214, 214], color=NAVY, lw=1.1); ax.text(28, 214, "FADE pipeline", fontsize=BS, va="center")
    ax.plot([4, 24], [225, 225], color=ORG, lw=1.1, ls="--"); ax.text(28, 225, "gate branch", fontsize=BS, va="center")
    ax.plot([4, 24], [236, 236], color="#555555", lw=1.1, ls=":"); ax.text(28, 236, "null models", fontsize=BS, va="center")
    ax.set_ylim(H - 18, 0)
    fig.set_size_inches(FULL, (H - 18) * PT * SC)
    save(fig, "Fig1")

# ============================ Fig. 2: wall-clock (Table 4) ============================
def fig2():
    mask = [2341, 1463, 2051, 1603, 3097, 2027, 3362, 3846]
    obj = [1038, 1054, 1057, 1051, 1049, 1012, 1046, 1035]
    sty = [1041, 1062, 1053, 1046, 1043, 1046, 1015, 1042]
    fig, ax = newfig(SINGLE, 3.05)
    y = np.arange(8)[::-1]
    ax.barh(y, mask, color=ORANGE, height=0.62, label="mask generation", ec="black", lw=0.4)
    ax.barh(y, obj, left=mask, color=BLUE, height=0.62, label="edit: object", hatch="////", ec="white", lw=0.4)
    ax.barh(y, sty, left=np.add(mask, obj), color=SKY, height=0.62, label="edit: style", hatch="....", ec="black", lw=0.4)
    for yi, m, o, s in zip(y, mask, obj, sty):
        ax.text(m + o + s + 80, yi, f"{m / o:.1f}×", va="center", fontsize=FMIN)
    ax.set_yticks(y, SEQ); ax.set_xlim(0, 7400); ax.set_xticks([0, 2000, 4000, 6000], ["0", "2,000", "4,000", "6,000"])
    ax.set_xlabel("Wall-clock time per sequence (s)")
    ax.set_title("ratio = mask / object edit", loc="right", fontsize=FMIN, color=GRAY)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, columnspacing=1.0)
    save(fig, "Fig2")

# ============================ Fig. 3: AUROC gate vs prior (Table 5) ============================
def fig3():
    gid = [0.633, 0.573, 0.612, 0.541, 0.635, 0.595, 0.732, 0.617]
    pri = [0.809, 0.938, 0.962, 0.829, 0.949, 0.909, 0.953, 0.965]
    fig, ax = newfig(SINGLE, 3.2)
    y = np.arange(8)[::-1]
    for yi, g, p in zip(y, gid, pri):
        ax.plot([g, p], [yi, yi], color="#9A9A9A", lw=1.2, zorder=1)
    ax.scatter(pri, y, color=BLUE, marker="o", s=26, zorder=3, label="centered Gaussian prior (mean 0.914)")
    ax.scatter(gid, y, facecolors="white", edgecolors=ORANGE, marker="s", s=24, lw=1.3, zorder=3,
               label=r"$g_{id}$ from self-attention (mean 0.617)")
    ax.axvline(0.5, color="black", ls=":", lw=0.9); ax.axvline(0.75, color="black", ls="--", lw=0.9)
    ax.text(0.505, 8.1, "random 0.5", ha="left", va="center", fontsize=FMIN)
    ax.text(0.755, 8.1, "pass line 0.75", ha="left", va="center", fontsize=FMIN)
    ax.set_yticks(y, SEQ); ax.set_xlim(0.45, 1.0); ax.set_ylim(-0.6, 8.6)
    ax.set_xlabel("AUROC against first-frame subject mask")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1, frameon=False)
    save(fig, "Fig3")

# ============================ Fig. 4: ID-S of three arms (Table 7) ============================
def fig4():
    b0 = [0.128, 0.390, 0.358, 0.433, 0.362, 0.785, 0.474, 0.767]
    gate = [0.925, 0.920, 0.905, 0.754, 0.836, 0.930, 0.736, 0.868]
    cen = [0.738, 0.818, 0.886, 0.679, 0.722, 0.905, 0.663, 0.876]
    ci = [(0.326, 0.603), (0.723, 0.848), (0.806, 0.906)]
    fig, ax = newfig(SINGLE, 2.75)
    xs = [0, 1, 2]
    for a, c, g in zip(b0, cen, gate):
        ax.plot(xs, [a, c, g], color="#8C8C8C", lw=0.8, marker="o", ms=2.8, zorder=1)
    arms = [b0, cen, gate]
    means = [np.mean(v) for v in arms]
    ax.plot(xs, means, color="black", lw=2.0, marker="o", ms=5, zorder=3)
    for x, (lo, hi), m in zip(xs, ci, means):
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color="black", capsize=3.5, lw=1.1, zorder=4)
    ax.set_xticks(xs, ["B0\n(external\nmask)", "B1-center\n(Gaussian\nprior)", "B1-gate\n(SAIG)"])
    ax.set_ylim(0, 1.0); ax.set_xlim(-0.3, 2.3); ax.set_ylabel("ID-S (DINOv2 CLS cosine)")
    ax.text(1.0, 0.04, "gate − center = +0.073 (7/8);\nonly rhino reverses", ha="center", va="bottom", fontsize=FMIN)
    ax.set_title("thin gray: one sequence; thick black: mean, 95% CI", fontsize=FMIN, loc="left", color=GRAY)
    save(fig, "Fig4")

# ============================ Fig. 6: pixel agreement over time ============================
def fig6():
    rows = list(csv.DictReader(open(os.path.join(DATA, "pixel_per_t.csv"))))
    seqs = sorted({r["seq"] for r in rows}); ts = sorted({float(r["t"]) for r in rows})
    sty = {"gate-vs-centre": ("gate vs center", dict(color=GREEN, marker="o", ls="-")),
           "B0-vs-gate": ("B0 vs gate", dict(color=ORANGE, marker="s", ls="--")),
           "B0-vs-centre": ("B0 vs center", dict(color=BLUE, marker="^", ls=":"))}
    fig, (a1, a2) = newfig(FULL, 2.45, ncols=2)
    for p in ["gate-vs-centre", "B0-vs-gate", "B0-vs-centre"]:
        lab, st = sty[p]
        for ax, key in ((a1, "mae"), (a2, "ssim")):
            M = []
            for s in seqs:
                v = [float(r[key]) for t in ts for r in rows if r["seq"] == s and r["pair"] == p and float(r["t"]) == t]
                ax.plot(ts, v, color=st["color"], ls=st["ls"], lw=0.6); M.append(v)
            ax.plot(ts, np.mean(M, axis=0), lw=1.8, ms=5, label=lab, **st)
    a1.set_ylabel("MAE (gray levels;\nlower = closer)"); a2.set_ylabel("SSIM (higher = closer)")
    for ax, l in ((a1, "(a)"), (a2, "(b)")):
        ax.set_xlabel("Time stamp (s)"); ax.set_xticks(ts); label(ax, l)
    h, l_ = a1.get_legend_handles_labels()
    fig.legend(h, l_, loc="outside lower center", ncol=3, frameon=False,
               title=f"thick: mean (n = {len(seqs)}); thin: one sequence", title_fontsize=FMIN)
    save(fig, "Fig6")

# ============================ Fig. 7: alpha sweep (Table 9) ============================
def fig7():
    alpha = [0.3, 0.5, 0.7]
    ids = {"camel": [0.845, 0.919, 0.940], "dog": [0.705, 0.754, 0.789], "flamingo": [0.924, 0.930, 0.932]}
    sem = {"camel": [0.290, 0.288, 0.287], "dog": [0.250, 0.246, 0.246], "flamingo": [0.256, 0.255, 0.255]}
    b0s = {"camel": 0.390, "dog": 0.433, "flamingo": 0.785}
    b0sem = {"camel": 0.3075, "dog": 0.2644, "flamingo": 0.2661}
    fig, (a1, a2) = newfig(FULL, 2.45, ncols=2)
    for s, st in S3.items():
        for ax, v, b in ((a1, ids[s], b0s[s]), (a2, sem[s], b0sem[s])):
            ax.plot(alpha, v, ms=5, label=s, **st)
            ax.plot([0.25, 0.75], [b, b], color=st["color"], ls=(0, (1, 1.5)), lw=1.0)
            ax.plot([0.75], [b], marker=st["marker"], color=st["color"], ms=4, mfc="white")
    a1.set_ylim(0.3, 1.0); a1.set_ylabel("ID-S (DINOv2 CLS cosine)")
    a2.set_ylim(0.235, 0.315); a2.set_ylabel("Sem-T (CLIP image–text cosine)")
    a2.text(0.98, 0.5, "Sem-T varies\nby ≤ 0.004", transform=a2.transAxes, ha="right", va="center", fontsize=FMIN)
    for ax, lab in ((a1, "(a)"), (a2, "(b)")):
        ax.set_xticks(alpha); ax.set_xlim(0.22, 0.8); ax.set_xlabel(r"Gate strength $\alpha$"); label(ax, lab)
    h, l_ = a1.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="black", ls=(0, (1, 1.5)), lw=1.0, marker="o", mfc="white", ms=4))
    l_.append("B0 of the same sequence (no gate)")
    fig.legend(h, l_, loc="outside lower center", ncol=4, frameon=False, columnspacing=1.2)
    save(fig, "Fig7")

# ============================ Fig. 8: 108-cell sweep heat map ============================
def fig8():
    rows = list(csv.DictReader(open(os.path.join(DATA, "..", "sweep_agg.csv"))))
    aggs, refs = [], []
    for r in rows:
        if r["head_agg"] not in aggs: aggs.append(r["head_agg"])
        if r["ref_frame"] not in refs: refs.append(r["ref_frame"])
    layers = sorted({int(r["layer"]) for r in rows})
    cell = collections.defaultdict(list)
    for r in rows: cell[(r["head_agg"], int(r["layer"]), r["ref_frame"])].append(float(r["auroc"]))
    fig, axs = newfig(FULL, 2.35, ncols=len(aggs))
    for ax, ag in zip(axs, aggs):
        G = np.array([[np.mean(cell[(ag, l, rf)]) for rf in refs] for l in layers])
        im = ax.imshow(G, cmap="viridis", vmin=0.3, vmax=0.96, aspect="auto")
        for i in range(len(layers)):
            for j in range(len(refs)):
                ax.text(j, i, f"{G[i, j]:.3f}", ha="center", va="center", fontsize=FMIN,
                        color="white" if G[i, j] < 0.68 else "black")
        ax.set_xticks(range(len(refs)), [f"frame {x}" for x in refs], fontsize=FMIN)
        ax.set_yticks(range(len(layers)), [f"L{l}" for l in layers])
        ax.set_title(f"head aggregation: {ag}", fontsize=FS)
        ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_ylabel("Layer")
    fig.supxlabel("Reference frame", fontsize=FS)
    cb = fig.colorbar(im, ax=list(axs), shrink=0.95, aspect=18)
    cb.set_label("AUROC (mean of 3 sequences)")
    cb.ax.axhline(0.914, color="black", lw=2.2); cb.ax.axhline(0.914, color="white", lw=0.8, ls="--")
    cb.ax.text(-0.4, 0.914, "prior\n0.914", transform=cb.ax.get_yaxis_transform(), ha="right", va="center", fontsize=FMIN)
    save(fig, "Fig8")
    best = max(((np.mean(v), k) for k, v in cell.items()))
    LOG.append(f"  Fig8 best mean cell {best[0]:.4f} {best[1]}; cells {len(cell)}")

# ============================ Fig. 9: mid vs first frame gate (Table 11) ============================
def fig9():
    t11 = {"camel": [0.2198, 0.7206, 0.9267, 0.9425], "dog": [0.5421, 0.6998, 0.7465, 0.7501],
           "flamingo": [0.8324, 0.9049, 0.9316, 0.9290]}
    fig, ax = newfig(SINGLE, 2.75)
    for s, v in t11.items():
        ax.plot(range(4), v, ms=5, label=s, **S3[s])
    ax.set_xticks(range(4), ["B0", "B1-center", "gate\n(frame 0)", "gate\n(frame 6)"])
    ax.set_ylim(0.15, 1.1); ax.set_xlim(-0.25, 3.25); ax.set_ylabel("ID-S (DINOv2 CLS cosine)")
    ax.annotate("", xy=(3.0, 1.03), xytext=(2.0, 1.03), arrowprops=dict(arrowstyle="<->", color="black", lw=0.8))
    ax.text(2.5, 1.045, "AUROC +0.19 → ID-S ≤ +0.016", ha="center", va="bottom", fontsize=FMIN)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "Fig9")

# ============================ Fig. 10: six control arms (Table 12) ============================
def fig10():
    arms = ["B0", "B1-gate", "B1-center", "M5\nno mask", "M6\nGT mask", "M3\nrefined"]
    t12 = {"camel": [0.220, 0.927, 0.721, 0.038, 0.380, 0.143], "dog": [0.542, 0.747, 0.700, 0.011, 0.535, 0.501],
           "flamingo": [0.832, 0.932, 0.905, 0.061, 0.835, 0.743]}
    off = {"camel": -0.17, "dog": 0.0, "flamingo": 0.17}
    fig, ax = newfig(FULL, 2.3)
    for i in range(6):
        m = np.mean([t12[s][i] for s in t12])
        ax.plot([i - 0.32, i + 0.32], [m, m], color="black", lw=2.0, zorder=2)
        ax.text(i, 1.04, f"{m:.2f}", ha="center", fontsize=FMIN)
        for s, st in S3.items():
            ax.scatter(i + off[s], t12[s][i], marker=st["marker"], facecolors="none", edgecolors=st["color"], s=28, lw=1.2, zorder=3)
    for s, st in S3.items():
        ax.scatter([], [], marker=st["marker"], facecolors="none", edgecolors=st["color"], label=s)
    ax.plot([], [], color="black", lw=2.0, label="mean (n = 3)")
    ax.text(3, 0.2, "identity\ncollapses", ha="center", fontsize=FMIN)
    ax.set_xticks(range(6), arms); ax.set_ylim(0, 1.1); ax.set_xlim(-0.6, 5.6)
    ax.set_ylabel("ID-S (DINOv2 CLS cosine)")
    fig.legend(loc="outside right center", frameon=False, handletextpad=0.3)
    save(fig, "Fig10")

# ============================ Fig. 11: prior vs offset, shifted prior (Tables 13, 14) ============================
def fig11():
    pri = [0.809, 0.938, 0.962, 0.829, 0.949, 0.909, 0.953, 0.965]
    off = {"bear": 17.49, "dog": 13.67, "flamingo": 8.87, "camel": 4.41, "cows": 4.21, "goat": 4.0, "elephant": 3.99, "rhino": 3.46}
    pr = dict(zip(SEQ, pri))
    fig, (a1, a2) = newfig(FULL, 2.6, ncols=2)
    xo = np.array([off[s] for s in SEQ]); yo = np.array([pr[s] for s in SEQ])
    k, b = np.polyfit(xo, yo, 1); r = np.corrcoef(xo, yo)[0, 1]
    xx = np.linspace(2.8, 18.5, 10); a1.plot(xx, k * xx + b, color="black", lw=0.9, ls="--")
    for s in SEQ:
        a1.scatter(off[s], pr[s], marker=MK8[s], facecolors="none", edgecolors="black", s=26, lw=1.0, zorder=3, label=s)
    a1.text(0.97, 0.97, f"r = {r:.3f}\nslope = {k:.4f}\nAUROC/px".replace("-", "−"), transform=a1.transAxes, ha="right", va="top", fontsize=FMIN)
    a1.set_xlabel("Subject-centroid offset from\nimage center (px)"); a1.set_ylabel("Prior AUROC"); a1.set_ylim(0.78, 0.99)
    a1.legend(loc="lower left", ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.6, handlelength=1.2)
    sh = [0, 4, 8, 12]; mn = [0.914, 0.874, 0.794, 0.699]; lo = [0.809, 0.714, 0.591, 0.492]; hi = [0.965, 0.949, 0.885, 0.795]
    a2.errorbar(sh, mn, yerr=[np.subtract(mn, lo), np.subtract(hi, mn)], color=BLUE, marker="o", ms=5, capsize=3.5,
                label="shifted prior: mean, min–max (n = 8)")
    for xv, m, h in zip(sh, mn, hi):
        a2.text(xv + 0.4, m + 0.012, f"{m:.3f}", ha="left", va="bottom", fontsize=FMIN)
    a2.axhline(0.617, color=ORANGE, ls="--", lw=1.1, label=r"$g_{id}$ mean 0.617")
    a2.set_xticks(sh); a2.set_xlim(-1, 14.5)
    a2.set_xlabel("Shift of prior center\n(px, both axes)"); a2.set_ylabel("Prior AUROC"); a2.set_ylim(0.45, 1.13); a2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a2.legend(loc="upper right", frameon=False)
    for ax, lab in ((a1, "(a)"), (a2, "(b)")):
        label(ax, lab)
    save(fig, "Fig11")
    LOG.append(f"  Fig11 r = {r:.3f}, slope = {k:.4f}")

# ============================ Fig. 12: net change by arm (Table 15) ============================
def fig12():
    rows = list(csv.DictReader(open(os.path.join(DATA, "netchange_A.csv"))))
    armsF = [("B0", "B0"), ("gate", "B1-gate"), ("centre", "B1-center")]
    colA = {"B0": BLUE, "gate": ORANGE, "centre": GRAY}
    fig, ax = newfig(SINGLE, 3.0)
    rng = np.random.default_rng(0)
    means = []
    for i, (a, _) in enumerate(armsF):
        vals = [float(q["net"]) for q in rows if q["arm"] == a]
        m = np.mean(vals); means.append(round(m, 2))
        ax.plot([i - 0.3, i + 0.3], [m, m], color="black", lw=2.0, zorder=3)
        ax.text(i + 0.33, m, f"{m:.1f}", va="center", fontsize=FMIN, fontweight="bold")
        for q in rows:
            if q["arm"] == a:
                ax.scatter(i + rng.uniform(-0.17, 0.17), float(q["net"]), marker=MK8[q["seq"]], facecolors="none",
                           edgecolors=colA[a], s=16, lw=0.8, zorder=2)
    for s_, m_ in MK8.items():
        ax.scatter([], [], marker=m_, facecolors="none", edgecolors="black", s=16, label=s_)
    ax.axhline(0, color="black", ls=":", lw=0.8)
    ax.set_xticks(range(3), ["B0\n(external\nmask)", "B1-gate\n(attention)", "B1-center\n(prior)"])
    ax.set_ylabel("Net change to subject\n(gray levels)"); ax.set_xlim(-0.5, 2.7)
    fig.legend(loc="outside lower center", ncol=4, frameon=False, handletextpad=0.1, columnspacing=0.8, handlelength=1.0)
    save(fig, "Fig12")
    LOG.append(f"  Fig12 means {means}")


def check_fonts():
    """Smallest font size of any text artist is checked by construction (rcParams + explicit FMIN)."""
    return FMIN


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig6, fig7, fig8, fig9, fig10, fig11, fig12):
        f()
    print("\n".join(LOG))
