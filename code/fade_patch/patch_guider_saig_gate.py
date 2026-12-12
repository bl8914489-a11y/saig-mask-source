"""Add an environment-switched identity-gate injection point to the FADE guider.

Why this patch is needed:
  mask/<seq>.pt is a (49,480,720) bool tensor; FADE applies
    max_pool2d(8x8) -> max over each group of 4 frames -> 13x60x90 -> dilate -> mask.bool()
  The final .bool() would turn the soft weights (1 - 0.5 * g_up) back into ones, so the gate must be
  injected at that line, and only when SAIG_GID is set.

Safety:
  - Without SAIG_GID the original branch `mask = mask.bool()` runs, the same path as B0;
  - the file is backed up to <file>.bak_saig first, and the patch aborts unless
    `mask = mask.bool()` occurs exactly once.
"""
import argparse
import os
import shutil

TARGET = "<FADE>/diffusion_core/guiders/guidance_editing_cogvideo.py"
OLD = "            mask = mask.bool()"
NEW = '''            _saig_gid = __import__('os').environ.get('SAIG_GID', '')
            if _saig_gid:
                import numpy as _snp
                _g = _snp.load(_saig_gid).astype('float32').clip(0.0, 1.0)
                _gt = torch.from_numpy(_g).to(device=mask.device, dtype=mask.dtype)
                _gt = _gt.unsqueeze(0).expand(mask.shape[0], -1, -1)
                mask = mask * (1.0 - 0.5 * _gt)
                print("SAIG_GATE_APPLIED", _saig_gid, "mean=%.4f" % float(mask.mean()),
                      flush=True)
            else:
                mask = mask.bool()'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=TARGET)
    ap.add_argument("--check", action="store_true", help="check only, do not modify")
    args = ap.parse_args()

    if not os.path.exists(args.file):
        print("NO_FILE", args.file)
        return 2
    src = open(args.file, encoding="utf-8").read()
    n_old = src.count(OLD)
    n_gate = src.count("SAIG_GATE_APPLIED")
    print("TARGET", args.file)
    print("COUNT_MASK_BOOL", n_old)
    print("COUNT_GATE_APPLIED", n_gate)

    if n_gate == 1:
        print("ALREADY_PATCHED")
        return 0
    if n_old != 1:
        print("ABORT: `mask = mask.bool()` occurs %d times, not once; nothing changed" % n_old)
        return 3
    if "import os" not in src.split("mask = mask.bool()")[0]:
        print("NOTE: the file does not import os; the injected block uses __import__('os')")
    if args.check:
        print("CHECK_OK (not modified)")
        return 0

    bak = args.file + ".bak_saig"
    if not os.path.exists(bak):
        shutil.copy2(args.file, bak)
        print("BACKUP", bak)
    out = src.replace(OLD, NEW, 1)
    with open(args.file, "w", encoding="utf-8") as f:
        f.write(out)
    chk = open(args.file, encoding="utf-8").read()
    print("WROTE", args.file)
    print("VERIFY_GATE", chk.count("SAIG_GATE_APPLIED"))
    print("VERIFY_ORIG_PRINT", chk.count("mask = mask.bool()"))
    print("RESULT: PATCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
