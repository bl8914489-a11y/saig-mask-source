# -*- coding: utf-8 -*-
"""Final edit-magnitude measurement: subject-region change above the untouched-background floor."""
import csv, os, subprocess
import numpy as np
from PIL import Image

FF = "ffmpeg"
BASE = "<OUT>"
FR = os.path.join(BASE, "frames")
PX = "<OUT>"
SRC = "<OUT>"
ANN = "<OUT>"
SEQS = ["camel", "dog", "flamingo"]
TIMES = [2, 4, 6, 8, 10]
W, H = 720, 480
os.makedirs(FR, exist_ok=True)


def src_frame(seq, t):
    p = os.path.join(FR, "src_%s_%d.png" % (seq, t))
    if not os.path.exists(p):
        subprocess.run([FF, "-y", "-ss", "%d.000" % t, "-i", os.path.join(SRC, seq + ".mp4"),
                        "-frames:v", "1", "-update", "1", p],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    im = Image.open(p).convert("RGB").resize((W, H), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)


def subj_mask(seq, idx):
    a = np.asarray(Image.open(os.path.join(ANN, seq, "%05d.png" % idx)))
    if a.ndim == 3:
        a = a[..., 0]
    mx = int(a.max())
    b = (a >= (1 if mx <= 1 else 128)).astype(np.uint8) if mx else np.zeros(a.shape, np.uint8)
    return np.asarray(Image.fromarray(b).resize((W, H), Image.NEAREST)) >= 1


rows = []
for seq in SEQS:
    for t in TIMES:
        S = src_frame(seq, t)
        m = subj_mask(seq, t * 4)
        bg = ~m
        for arm, pref in (("B0", "B0"), ("B1-gate", "gate"), ("B1-centre", "center")):
            A = np.asarray(Image.open(os.path.join(PX, "%s_%s_%d.png" % (pref, seq, t))).convert("RGB"),
                           dtype=np.float32)
            d = np.abs(S - A).mean(axis=2)
            ms, mb = float(d[m].mean()), float(d[bg].mean())
            rows.append(dict(seq=seq, t=t, arm=arm, subj=ms, bg=mb, excess=ms - mb,
                             frac15=float((d[m] > 15).mean())))

with open(os.path.join(BASE, "edit_magnitude.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

print("%-10s %-8s %-8s %-8s %-8s" % ("arm", "MAE_sub", "MAE_bg", "excess", "frac>15"))
for arm in ("B0", "B1-gate", "B1-centre"):
    R = [r for r in rows if r["arm"] == arm]
    print("%-10s %-8.2f %-8.2f %-8.2f %-8.3f" % (
        arm, np.mean([r["subj"] for r in R]), np.mean([r["bg"] for r in R]),
        np.mean([r["excess"] for r in R]), np.mean([r["frac15"] for r in R])))

print("\nexcess (subject minus background), per sequence")
print("%-10s %-8s %-8s %-8s" % ("arm", "camel", "dog", "flamingo"))
for arm in ("B0", "B1-gate", "B1-centre"):
    vals = []
    for seq in SEQS:
        R = [r for r in rows if r["arm"] == arm and r["seq"] == seq]
        vals.append(np.mean([r["excess"] for r in R]))
    print("%-10s %-8.2f %-8.2f %-8.2f" % (arm, vals[0], vals[1], vals[2]))
print("\nsaved edit_magnitude.csv")
