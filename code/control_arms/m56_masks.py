"""M5/M6 control masks.
  none_<seq>.pt : all ones (editing region unrestricted)
  gt_<seq>.pt   : DAVIS annotation (palette index > 0), nearest-neighbor resized per frame to the FADE mask size
Both have the same shape and dtype as mask/<seq>.pt written by generate_mask.py."""
import sys, os, numpy as np, torch
from PIL import Image
seq = sys.argv[1]; ann_seq = sys.argv[2] if len(sys.argv) > 2 else seq
F = "<FADE>"; ANN = "<DATA>/DAVIS/Annotations/480p/" + ann_seq
ref = torch.load(f"{F}/mask/{seq}.pt", map_location="cpu")
N, H, W = ref.shape
print("REF", tuple(ref.shape), ref.dtype, float(ref.float().mean()))
none = torch.ones_like(ref)
files = sorted(f for f in os.listdir(ANN) if f.endswith(".png"))[:N]
assert len(files) == N, (len(files), N)
gt = []
for f in files:
    a = np.asarray(Image.open(os.path.join(ANN, f)))
    if a.ndim == 3: a = a[..., 0]
    b = Image.fromarray(((a > 0) * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)
    gt.append(np.asarray(b) > 127)
gt = torch.from_numpy(np.stack(gt)).to(ref.dtype)
if ref.dtype.is_floating_point and float(ref.max()) > 1.5: gt = gt * 255
torch.save(none, f"{F}/mask/none_{seq}.pt"); torch.save(gt, f"{F}/mask/gt_{seq}.pt")
print("WROTE none/gt", tuple(gt.shape), gt.dtype, "gt_mean=%.4f" % float((gt > 0).float().mean()))
