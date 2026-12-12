# -*- coding: utf-8 -*-
"""Net change per time point (the net-change part of code/eval/m6.py, line for line, without the CLIP part).

Definition (as in m6.py):
  source  <FADE>/input/<seq>.mp4, all frames decoded with ffmpeg
  edited  <OUT>/output/{b0,b1,b1c}_<seq>.mp4 (B0 / gate / center)
  mask    DAVIS Annotations/480p/<seq>/, i-th file for source frame i
  N       = min(#annotations, #source frames, #frames of each arm)
  frames  t5 = linspace(0, N-1, 5).astype(int) (at 4 fps, N=49 -> frames 0,12,24,36,48 = 0,3,6,9,12 s)
  gray    PIL convert("L"); edited frames are resized to the source size if they differ (PIL bicubic, no crop)
  inside/outside = mean |src - arm| inside/outside the mask; net = mean(inside) - mean(outside) (averaged per sequence)

--times paper  also uses the paper time points: frames 8,16,24,32,40 (t = 2,4,6,8,10 s at 4 fps).
Also writes align_check.csv: B0 outside-mask MAE at the middle frame for two alignments
("resize to source size" vs "center-crop the source to 720x480").
"""
import argparse, csv, os, subprocess, tempfile
import numpy as np
from PIL import Image

SEQS = ["bear", "camel", "cows", "dog", "elephant", "flamingo", "goat", "rhino"]
ARMS = [('B0', 'b0'), ('gate', 'b1'), ('centre', 'b1c')]
ANN = "<DATA>/DAVIS/Annotations/480p"
JPG = "<DATA>/DAVIS/JPEGImages/480p"
OUT = "<OUT>/output"


def frames(video, dst):
    os.makedirs(dst, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, os.path.join(dst, "%04d.png")], check=True)
    return [os.path.join(dst, f) for f in sorted(os.listdir(dst))]


def load_mask(p):
    a = np.asarray(Image.open(p))
    if a.ndim == 3: a = a[..., 0]
    return a > 0


def net_at(src_path, arm_path, mask):
    a = np.asarray(Image.open(src_path).convert("L"), dtype=np.float64)
    b = np.asarray(Image.open(arm_path).convert("L"), dtype=np.float64)
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0])), dtype=np.float64)
    d = np.abs(a - b); m = mask
    if m.shape != d.shape:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((d.shape[1], d.shape[0]), Image.NEAREST)) > 127
    if m.sum() == 0 or (~m).sum() == 0:
        return None
    return float(d[m].mean()), float(d[~m].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="<OUT>/results2")
    ap.add_argument("--src", choices=["fade_input", "davis_jpg"], default="fade_input",
                    help="diagnostic only: use DAVIS JPEG frame i instead of frame i of input/<seq>.mp4")
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="nc_")
    rows = {"m6": [], "paper": []}
    align = []
    for seq in a.seqs:
        ann = os.path.join(ANN, seq)
        afiles = sorted(f for f in os.listdir(ann) if f.endswith(".png"))
        masks_all = [load_mask(os.path.join(ann, f)) for f in afiles]
        if a.src == "fade_input":
            src_files = frames(f"<FADE>/input/{seq}.mp4", os.path.join(tmp, f"src_{seq}"))
        else:
            src_files = [os.path.join(JPG, seq, f) for f in sorted(os.listdir(os.path.join(JPG, seq))) if f.endswith(".jpg")]
        arm_files = {name: frames(os.path.join(OUT, f"{tag}_{seq}.mp4"), os.path.join(tmp, f"{tag}_{seq}"))
                     for name, tag in ARMS if os.path.exists(os.path.join(OUT, f"{tag}_{seq}.mp4"))}
        N = min([len(masks_all), len(src_files)] + [len(f) for f in arm_files.values()])
        t5 = np.linspace(0, N - 1, 5).astype(int)
        tp = [i for i in (8, 16, 24, 32, 40) if i < N]
        sz = Image.open(src_files[0]).size
        print(f"[{seq}] ann={len(masks_all)} src={len(src_files)} srcsize={sz} arms={ {k: len(v) for k, v in arm_files.items()} } N={N} t5={list(t5)}", flush=True)
        for mode, idxs in (("m6", t5), ("paper", tp)):
            for name, files in arm_files.items():
                for i in idxs:
                    r = net_at(src_files[i], files[i], masks_all[i])
                    if r is None: continue
                    rows[mode].append(dict(seq=seq, frame=int(i), t=round(i / 4.0, 2), arm=name,
                                           inside=r[0], outside=r[1], net=r[0] - r[1]))
        # alignment check: B0 at frame N//2
        if "B0" in arm_files:
            i = N // 2
            s = Image.open(src_files[i]).convert("L"); b = Image.open(arm_files["B0"][i]).convert("L")
            m = masks_all[i]
            sa = np.asarray(s, np.float64)
            st = np.asarray(b.resize(s.size), np.float64)
            mm = m if m.shape == sa.shape else (np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize(s.size, Image.NEAREST)) > 127)
            stretch = float(np.abs(sa - st)[~mm].mean())
            crop = float("nan")
            if s.size == (854, 480) and b.size == (720, 480):
                x0 = (854 - 720) // 2
                sc = sa[:, x0:x0 + 720]; bc = np.asarray(b, np.float64); mc = mm[:, x0:x0 + 720]
                crop = float(np.abs(sc - bc)[~mc].mean())
            align.append(dict(seq=seq, frame=i, src_size="%dx%d" % s.size, arm_size="%dx%d" % b.size,
                              outside_mae_stretch=stretch, outside_mae_centercrop=crop))
    rnd = lambda r: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    fn = {"m6": "netchange8_per_t%s.csv" % a.tag, "paper": "netchange8_paper_t%s.csv" % a.tag}
    for mode, rs in rows.items():
        with open(os.path.join(a.outdir, fn[mode]), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seq", "frame", "t", "arm", "inside", "outside", "net"]); w.writeheader()
            for r in rs: w.writerow(rnd(r))
        print("wrote", fn[mode], len(rs))
        for seq in a.seqs:
            for name, _ in ARMS:
                sub = [r for r in rs if r["seq"] == seq and r["arm"] == name]
                if sub:
                    I = np.mean([r["inside"] for r in sub]); O = np.mean([r["outside"] for r in sub])
                    print(f"  {mode:5s} {seq:9s} {name:6s} inside={I:.4f} outside={O:.4f} net={I-O:.4f} n={len(sub)}")
    with open(os.path.join(a.outdir, "align_check%s.csv" % a.tag), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(align[0].keys())); w.writeheader()
        for r in align: w.writerow(rnd(r))
    for r in align: print("ALIGN", rnd(r))


if __name__ == "__main__":
    main()
