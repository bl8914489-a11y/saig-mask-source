# -*- coding: utf-8 -*-
"""Pixel agreement per time point for all 8 sequences (edited videos in <OUT>/output; pixel part only).

Same definitions as code/eval/paper_per_t.py:
  MAE    = mean |a - b| over the three RGB channels (0-255)
  SSIM   = global mean of an 11x11 box-window SSIM (r=5) on gray (RGB mean), C1=(0.01*255)^2, C2=(0.03*255)^2
  frac15 = fraction of pixels whose channel-mean difference exceeds 15
  time points t = 2,4,6,8,10 s (4 fps -> frames 8,16,24,32,40)
"""
import csv, os, subprocess, sys
import numpy as np
from PIL import Image

FF = "ffmpeg"
BK = "<OUT>"  # folder holding input/, Annotations/480p/ and output/
SRC = os.path.join(BK, "input")
ANN = os.path.join(BK, "Annotations", "480p")
OUTDIR = "<OUT>/results2"
WORK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUTDIR, "_frames")
SEQS = ["bear", "camel", "cows", "dog", "elephant", "flamingo", "goat", "rhino"]
TS = [2, 4, 6, 8, 10]
W, H = 720, 480


def vids(seq):
    O = "<OUT>/output"
    return {"B0": "%s/b0_%s.mp4" % (O, seq), "gate": "%s/b1_%s.mp4" % (O, seq), "centre": "%s/b1c_%s.mp4" % (O, seq)}


def grab(video, t, dst):
    # same ffmpeg extraction command as the original script; PNGs are returned on stdout and written by Python
    p = subprocess.run([FF, "-y", "-loglevel", "error", "-ss", str(t), "-i", video, "-frames:v", "1",
                        "-f", "image2pipe", "-vcodec", "png", "-"], check=True, capture_output=True)
    with open(dst, "wb") as f:
        f.write(p.stdout)
    return Image.open(dst).convert("RGB")


def box(img, r=5):
    Hh, Ww = img.shape
    ii = np.pad(img, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(Hh) - r, 0, Hh); y1 = np.clip(np.arange(Hh) + r + 1, 0, Hh)
    x0 = np.clip(np.arange(Ww) - r, 0, Ww); x1 = np.clip(np.arange(Ww) + r + 1, 0, Ww)
    S = ii[np.ix_(y1, x1)] - ii[np.ix_(y0, x1)] - ii[np.ix_(y1, x0)] + ii[np.ix_(y0, x0)]
    return S / ((y1 - y0)[:, None] * (x1 - x0)[None, :])


def ssim(a, b):
    a = a.mean(axis=2); b = b.mean(axis=2)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = box(a), box(b)
    va, vb, vab = box(a * a) - ma ** 2, box(b * b) - mb ** 2, box(a * b) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * vab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())


def subj_mask(seq, idx):
    a = np.asarray(Image.open(os.path.join(ANN, seq, "%05d.png" % idx)))
    if a.ndim == 3: a = a[..., 0]
    mx = int(a.max())
    b = (a >= (1 if mx <= 1 else 128)).astype(np.uint8) if mx else np.zeros(a.shape, np.uint8)
    return np.asarray(Image.fromarray(b).resize((W, H), Image.NEAREST)) >= 1


def main():
    os.makedirs(WORK, exist_ok=True)
    pairs = [("gate-vs-centre", "gate", "centre"), ("B0-vs-gate", "B0", "gate"), ("B0-vs-centre", "B0", "centre")]
    pix, net = [], []
    for seq in SEQS:
        vs = vids(seq)
        for t in TS:
            im = {k: np.asarray(grab(v, t, os.path.join(WORK, "%s_%s_%d.png" % (k, seq, t))), np.float32) for k, v in vs.items()}
            for name, ka, kb in pairs:
                a, b = im[ka], im[kb]; d = np.abs(a - b)
                pix.append(dict(seq=seq, t=t, pair=name, mae=float(d.mean()), ssim=ssim(a, b),
                                frac15=float((d.mean(axis=2) > 15).mean())))
    rnd = lambda r: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
    for fn, rows in (("pixel_per_t_gpu8.csv", pix),):
        with open(os.path.join(OUTDIR, fn), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
            for r in rows: w.writerow(rnd(r))
        print("wrote", fn, len(rows))
    print("== Fig. 6 / Table 8: mean per time point ==")
    for seq in SEQS:
        for name, _, _ in pairs:
            s = [r for r in pix if r["seq"] == seq and r["pair"] == name]
            print("%-9s %-15s MAE=%.4f SSIM=%.4f frac15=%.4f" % (seq, name, np.mean([r["mae"] for r in s]),
                  np.mean([r["ssim"] for r in s]), np.mean([r["frac15"] for r in s])))


if __name__ == "__main__":
    main()
