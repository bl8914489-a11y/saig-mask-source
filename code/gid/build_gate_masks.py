"""Turn g_id (13,1350) into the gate map masks/gid_<seq>.npy of shape (60,90).

Definition (as in the paper):
  - (13,1350) time mean -> (30,45) (1350 = 30x45, 2x2 patches) -> 2x upsampling -> (60,90)
  - min-max normalization to [0,1], giving g_up
  - the composition happens inside the FADE guider: mask_saig = mask_edit * (1 - 0.5 * g_up)
    (see code/fade_patch/patch_guider_saig_gate.py; applied on the 60x90 mask so that the 8x8 max-pool
    does not flatten the soft weights)
"""
import argparse
import os

import numpy as np

TPF = 1350
GH, GW = 30, 45
MH, MW = 60, 90


def gid_to_map(path):
    g = np.load(path)
    if g.ndim != 2 or g.shape[1] != TPF:
        raise ValueError("unexpected g_id shape %s" % (g.shape,))
    m = g.mean(axis=0).reshape(GH, GW)
    m = np.repeat(np.repeat(m, MH // GH, axis=0), MW // GW, axis=1)
    lo, hi = float(m.min()), float(m.max())
    m = (m - lo) / max(hi - lo, 1e-8)
    return m.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gid_dir", default="<FADE>/saig_out")
    ap.add_argument("--mask_dir", default="<FADE>/mask")
    ap.add_argument("--out_dir", default="<FADE>/masks")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seqs = ["bear", "camel", "cows", "dog", "elephant", "flamingo", "goat", "rhino"]
    n = 0
    for seq in seqs:
        gp = os.path.join(args.gid_dir, "%s_gid.npy" % seq)
        mp = os.path.join(args.mask_dir, "%s.pt" % seq)
        if not os.path.exists(gp):
            print("MISS_GID", seq)
            continue
        if not os.path.exists(mp):
            print("MISS_MASK", seq)
            continue
        g = gid_to_map(gp)
        out = os.path.join(args.out_dir, "gid_%s.npy" % seq)
        np.save(out, g)
        n += 1
        print("GIDMAP %-9s shape=%s min=%.4f mean=%.4f max=%.4f -> %s"
              % (seq, g.shape, g.min(), g.mean(), g.max(), out), flush=True)

    print("RESULT: GIDMAP_DONE n=%d" % n)
    return 0 if n == 8 else 2


if __name__ == "__main__":
    raise SystemExit(main())
