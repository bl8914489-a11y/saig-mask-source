"""Gate metric: AUROC of g_id and three null models (CPU only).

Acceptance criterion (frozen protocol): AUROC >= 0.75 and a lead of >= +0.05 over every null model.

Definition (fixed before the runs; the direction is set in advance and never chosen afterwards):
  - Positive class = DAVIS first-frame subject (GT = 1). The reverse direction (positive = background)
    is printed for checking only and is not used by the criterion.
  - g_id has shape (T=13, 1350), 1350 = 30x45 (CogVideoX latent 60x90 with 2x2 patches).
  - Mean over the 13 frames -> (30,45) -> 2x upsampling to (60,90), the FADE mask size.
  - GT: DAVIS Annotations/480p/<seq>/00000.png resized to (60,90).
  - Null models:
      center_gauss  centered 2-D Gaussian (sigma = 0.25 * min(H,W)), same size as g_id
      full_frame    constant ones (uniform attention over the frame)
      random_layer  g_id with its spatial layout permuted (fixed seed): same histogram, no structure
  - AUC by the Mann-Whitney rank-sum formula with tied ranks averaged (numpy implementation).
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

TPF = 1350
GH, GW = 30, 45      # latent token grid
MH, MW = 60, 90      # mask size


def auc_score(score, pos):
    """score: (N,) continuous; pos: (N,) bool positive class. Returns the AUC (tied ranks averaged)."""
    score = np.asarray(score, dtype=np.float64).ravel()
    pos = np.asarray(pos, dtype=bool).ravel()
    n = score.size
    n_pos = int(pos.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s_sorted = score[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def gid_map(path):
    g = np.load(path)
    if g.ndim != 2 or g.shape[1] != TPF:
        raise ValueError("unexpected g_id shape %s (want (T,%d))" % (g.shape, TPF))
    m = g.mean(axis=0).reshape(GH, GW)
    up = np.repeat(np.repeat(m, MH // GH, axis=0), MW // GW, axis=1)
    return up  # (60,90)


def gt_mask(png):
    """DAVIS annotations are palette (P) images whose pixel values are indices 0/1.

    Pitfall: convert('L') goes through the palette and maps index 1 to gray level 38, so any `>127`
    threshold marks everything as background. The raw indices are therefore read without a mode
    conversion, binarized first, then upsampled to (60,90). Both 0/1 and 0/255 encodings are accepted.
    """
    im = Image.open(png)
    a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    mx = int(a.max()) if a.size else 0
    if mx == 0:
        b = np.zeros(a.shape, dtype=np.uint8)
    else:
        b = (a >= (1 if mx <= 1 else 128)).astype(np.uint8)
    small = np.asarray(Image.fromarray(b).resize((MW, MH), Image.NEAREST))
    return small >= 1


def center_gauss():
    y = np.linspace(-1, 1, MH)[:, None]
    x = np.linspace(-1, 1, MW)[None, :]
    r2 = x ** 2 + y ** 2
    return np.exp(-r2 / (2 * 0.25 ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gid_dir", default="<FADE>/saig_out")
    ap.add_argument("--ann", default="<DATA>/DAVIS/Annotations/480p")
    ap.add_argument("--out", default="<OUT>/logs/auroc_gid.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seqs = ["bear", "camel", "cows", "dog", "elephant", "flamingo", "goat", "rhino"]
    rng = np.random.default_rng(args.seed)
    cg = center_gauss()
    ff = np.ones((MH, MW))
    rows = []

    for seq in seqs:
        gp = os.path.join(args.gid_dir, "%s_gid.npy" % seq)
        mp = os.path.join(args.ann, seq, "00000.png")
        if not (os.path.exists(gp) and os.path.exists(mp)):
            print("MISS %s gid=%s gt=%s" % (seq, os.path.exists(gp), os.path.exists(mp)))
            continue
        s = gid_map(gp)
        obj = gt_mask(mp)                 # positive class = subject
        bg = ~obj
        rl = s.ravel()[rng.permutation(s.size)].reshape(MH, MW)

        a_gid = auc_score(s, obj)
        a_bg = auc_score(s, bg)           # reverse direction, for checking only
        a_cg = auc_score(cg, obj)
        a_ff = auc_score(ff, obj)
        a_rl = auc_score(rl, obj)
        zero_max = max(a_cg, a_ff, a_rl)
        rows.append(dict(seq=seq, auc_gid=a_gid, auc_bg_rev=a_bg,
                         center_gauss=a_cg, full_frame=a_ff, random_layer=a_rl,
                         zero_max=zero_max, margin=a_gid - zero_max,
                         obj_ratio=float(obj.mean())))
        print("%-9s AUC_gid=%.4f  bg_rev=%.4f  cg=%.4f ff=%.4f rl=%.4f  margin=%+.4f  obj=%.3f"
              % (seq, a_gid, a_bg, a_cg, a_ff, a_rl, a_gid - zero_max, obj.mean()), flush=True)

    if not rows:
        print("NO_DATA")
        return 2

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    a = np.array([r["auc_gid"] for r in rows])
    m = np.array([r["margin"] for r in rows])
    print("MEAN_AUC_GID %.4f" % a.mean())
    print("MEAN_MARGIN %+.4f" % m.mean())
    print("MIN_AUC_GID %.4f" % a.min())
    print("MIN_MARGIN %+.4f" % m.min())
    gate = (a.mean() >= 0.75) and (m.mean() >= 0.05)
    print("GATE_AUROC", "PASS" if gate else "FAIL")
    print("RESULT: AUROC_DONE rows=%d" % len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
