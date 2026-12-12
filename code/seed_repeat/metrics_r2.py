"""Metrics for the seed-repeat and bear-rerun round (same definitions as the paper; functions copied verbatim).

ID-S / Sem-T : as code/eval/metrics_compare.py (DINOv2 vit_base_patch14_dinov2.lvd142m, DAVIS box enlarged by 10%,
               source and edited frame cropped with the same box, no rescaling of the edited video;
               CLIP ViT-B/32 full frame vs target prompt; mean over 13 evenly spaced frames; CPU)
cropCLIP     : as code/eval/m6.py (subject-box crop vs "a <target>")
net_change   : m6.py protocol A (frames 0/12/24/36/48, grayscale, edited video resized to the source size 854x480,
               mean |delta| inside the mask minus outside)
AUROC        : as code/eval/m2_auroc.py (g_id mean over 13 frames -> 30x45 -> 60x90; DAVIS first-frame GT at 60x90;
               Mann-Whitney with tied ranks averaged; centered prior = centered Gaussian, sigma = 0.25)

Usage:
  python metrics_r2.py --verify      # recompute on the original outputs <HOME>/ref_output and compare with the paper
  python metrics_r2.py               # score all new outputs in <OUT>/output_r2 -> <OUT>/results_r2/r2_metrics.csv
"""
import argparse, csv, glob, os, re, subprocess, tempfile, sys
import numpy as np
from PIL import Image

K = 13
FADE = "<FADE>"
ANN = "<DATA>/DAVIS/Annotations/480p"
INP = {"bear": "bear49"}   # bear uses the new common-format source video
PROMPTS = {"bear": ("bear", "panda"), "camel": ("camel", "horse"), "dog": ("dog", "wolf"),
           "flamingo": ("flamingo", "swan"), "cows": ("cow", "zebra"), "elephant": ("elephant", "rhinoceros"),
           "goat": ("goat", "sheep"), "rhino": ("rhinoceros", "hippopotamus")}


# ---------------- metrics_compare.py (verbatim) ----------------
def frames_of(video, tmpdir, tag):
    out = os.path.join(tmpdir, tag)
    os.makedirs(out, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, os.path.join(out, "%04d.png")], check=True)
    return [os.path.join(out, f) for f in sorted(os.listdir(out))]


def load_gt_boxes(ann_dir, n_frames):
    boxes = []
    for f in sorted(os.listdir(ann_dir))[:n_frames]:
        a = np.asarray(Image.open(os.path.join(ann_dir, f)))
        if a.ndim == 3:
            a = a[..., 0]
        ys, xs = np.nonzero(a)
        if ys.size == 0:
            boxes.append(None); continue
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        pad_y = int(0.1 * (y1 - y0 + 1)); pad_x = int(0.1 * (x1 - x0 + 1))
        boxes.append((max(0, x0 - pad_x), max(0, y0 - pad_y),
                      min(a.shape[1] - 1, x1 + pad_x), min(a.shape[0] - 1, y1 + pad_y)))
    return boxes


def crop(img, box):
    x0, y0, x1, y1 = box
    return img.crop((x0, y0, x1 + 1, y1 + 1))


# ---------------- m6.py (verbatim) ----------------
def load_mask(p):
    a = np.asarray(Image.open(p))
    if a.ndim == 3: a = a[..., 0]
    return a > 0


def bbox_pad(m, frac=0.1):
    ys, xs = np.nonzero(m)
    if ys.size == 0: return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    py = int(frac * (y1 - y0 + 1)); px = int(frac * (x1 - x0 + 1))
    H, W = m.shape
    return (int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(W, x1 + px + 1)), int(min(H, y1 + py + 1)))


# ---------------- m2_auroc.py (verbatim) ----------------
GH, GW, MH, MW = 30, 45, 60, 90
def auc(s, p):
    s = np.asarray(s, float).ravel(); p = np.asarray(p, bool).ravel()
    n = s.size; np_ = int(p.sum()); nn = n - np_
    if np_ == 0 or nn == 0: return float('nan')
    o = np.argsort(s, kind='mergesort'); ss = s[o]; r = np.empty(n); i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0; i = j + 1
    return float((r[p].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn))
def gmap(p):
    g = np.load(p); m = g.mean(axis=0).reshape(GH, GW)
    return np.repeat(np.repeat(m, MH // GH, 0), MW // GW, 1)
def gt60(p):
    im = Image.open(p); a = np.asarray(im)
    if a.ndim == 3: a = a[..., 0]
    mx = int(a.max()) if a.size else 0
    if im.mode == 'P':
        b = (a > 0).astype(np.uint8)
    else:
        b = np.zeros(a.shape, np.uint8) if mx == 0 else (a >= (1 if mx <= 1 else 128)).astype(np.uint8)
    return np.asarray(Image.fromarray(b).resize((MW, MH), Image.NEAREST)) >= 1
def cg():
    y = np.linspace(-1, 1, MH)[:, None]; x = np.linspace(-1, 1, MW)[None, :]
    return np.exp(-(x ** 2 + y ** 2) / (2 * 0.25 ** 2))


class Models:
    def __init__(self):
        import torch, timm
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.dino = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True).eval()
        cfg = timm.data.resolve_data_config({}, model=self.dino)
        self.dtf = timm.data.create_transform(**cfg)
        self.clipm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        self.clipp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def dino_feat(self, im):
        with self.torch.no_grad():
            return self.dino(self.dtf(im.convert("RGB")).unsqueeze(0)).float().numpy().ravel()

    def clip_img(self, im):
        with self.torch.no_grad():
            return self.clipm.get_image_features(**self.clipp(images=im.convert("RGB"), return_tensors="pt")).float().numpy().ravel()

    def clip_txt(self, texts):
        with self.torch.no_grad():
            return self.clipm.get_text_features(**self.clipp(text=texts, return_tensors="pt", padding=True)).float().numpy()


def video_metrics(M, seq, src, video, tmp, tag):
    init, tgt = PROMPTS[seq]
    ann = os.path.join(ANN, seq)
    src_files = frames_of(src, tmp, "src_" + seq)
    vfiles = frames_of(video, tmp, tag)
    # --- ID-S / Sem-T (metrics_compare definition; --target "a <tgt>" --init "a <init>")
    n = len(src_files)
    boxes = load_gt_boxes(ann, n)
    idx = np.linspace(0, n - 1, min(K, n)).astype(int)
    tf = M.clip_txt(["a " + tgt, "a " + init])
    m = min(len(vfiles), n)
    ids, semt = [], []
    for i in idx:
        if i >= m: continue
        box = boxes[i] if i < len(boxes) else None
        if box is None: continue
        a = M.dino_feat(crop(Image.open(src_files[i]), box)); b = M.dino_feat(crop(Image.open(vfiles[i]), box))
        ids.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        ei = M.clip_img(Image.open(vfiles[i])); ei = ei / (np.linalg.norm(ei) + 1e-12)
        semt.append(float(ei @ (tf[0] / (np.linalg.norm(tf[0]) + 1e-12))))
    # --- cropCLIP / net change (m6 definition)
    afiles = sorted(f for f in os.listdir(ann) if f.endswith(".png"))
    masks_all = [load_mask(os.path.join(ann, f)) for f in afiles]
    N = min(len(masks_all), len(src_files), len(vfiles))
    idx6 = np.linspace(0, N - 1, min(K, N)).astype(int)
    t5 = np.linspace(0, N - 1, 5).astype(int)
    masks = masks_all[:N]; bxs = [bbox_pad(mm) for mm in masks]
    te = M.clip_txt(["a " + tgt]).ravel(); te = te / np.linalg.norm(te)
    def emb(im):
        e = M.clip_img(im); return e / np.linalg.norm(e)
    cc = float(np.mean([float(emb(Image.open(vfiles[i]).crop(bxs[i])) @ te) for i in idx6]))
    ins, outs = [], []
    for i in t5:
        a = np.asarray(Image.open(src_files[i]).convert("L"), dtype=np.float64)
        b = np.asarray(Image.open(vfiles[i]).convert("L"), dtype=np.float64)
        if a.shape != b.shape:
            b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0])), dtype=np.float64)
        d = np.abs(a - b); mm = masks[i]
        if mm.shape != d.shape:
            mm = np.asarray(Image.fromarray((mm * 255).astype(np.uint8)).resize((d.shape[1], d.shape[0]), Image.NEAREST)) > 127
        if mm.sum() == 0 or (~mm).sum() == 0: continue
        ins.append(d[mm].mean()); outs.append(d[~mm].mean())
    return dict(ID_S=float(np.mean(ids)) if ids else float("nan"), Sem_T=float(np.mean(semt)) if semt else float("nan"),
                cropCLIP=cc, net_change=float(np.mean(ins) - np.mean(outs)), inside=float(np.mean(ins)),
                outside=float(np.mean(outs)), n_idS=len(ids))


def auroc_rows(gid_paths):
    rows = []
    for seq, seed, gp in gid_paths:
        m = gt60(os.path.join(ANN, seq, "00000.png"))
        a, p = auc(gmap(gp), m), auc(cg(), m)
        rows.append(dict(seq=seq, seed=seed, auroc_gid=a, auroc_centre_prior=p, margin=a - p, gid_file=gp))
    return rows


def write(path, rows):
    if not rows: return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("WROTE", path, len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out_dir", default="<OUT>/output_r2")
    ap.add_argument("--res", default="<OUT>/results_r2")
    args = ap.parse_args()
    M = Models()
    tmp = tempfile.mkdtemp(prefix="mr2_")
    rows = []
    if args.verify:
        ref = "<OUT>/output"
        for seq in ["camel", "dog", "flamingo"]:
            for arm, tag in (("B0", "b0"), ("B1-gate", "b1"), ("B1-centre", "b1c")):
                v = os.path.join(ref, f"{tag}_{seq}.mp4")
                if not os.path.exists(v): continue
                r = video_metrics(M, seq, f"{FADE}/input/{seq}.mp4", v, tmp, f"ref_{tag}_{seq}")
                rows.append(dict(seq=seq, arm=arm, seed="orig(A800)", **r)); print(rows[-1], flush=True)
        write(os.path.join(args.res, "verify_old_outputs.csv"), rows)
        ar = auroc_rows([(s, "orig(A800)", f"{FADE}/saig_out/{s}_gid.npy") for s in ["camel", "dog", "flamingo"]])
        write(os.path.join(args.res, "verify_old_auroc.csv"), ar)
        for r in ar: print(r)
        return
    pat = re.compile(r"^(b0|b1|b1c|m5_nomask|m6_gtmask)_([a-z\-]+)_s([a-z0-9]+)\.mp4$")
    armname = {"b0": "B0", "b1": "B1-gate", "b1c": "B1-centre", "m5_nomask": "M5-nomask", "m6_gtmask": "M6-gtmask"}
    for v in sorted(glob.glob(os.path.join(args.out_dir, "*.mp4"))):
        mm = pat.match(os.path.basename(v))
        if not mm: continue
        tag, seq, seed = mm.groups()
        r = video_metrics(M, seq, f"{FADE}/input/{INP.get(seq, seq)}.mp4", v, tmp, os.path.basename(v)[:-4])
        rows.append(dict(seq=seq, arm=armname[tag], seed=seed, **r)); print(rows[-1], flush=True)
    out = [dict(seq=r["seq"], arm=r["arm"], seed=r["seed"], **{"ID-S": r["ID_S"], "Sem-T": r["Sem_T"], "cropCLIP": r["cropCLIP"],
               "net_change": r["net_change"], "in": r["inside"], "out": r["outside"]}) for r in rows]
    write(os.path.join(args.res, "r2_metrics.csv"), out)
    gids = []
    for gp in sorted(glob.glob(f"{FADE}/saig_out/*_gid.npy")):
        b = os.path.basename(gp)[:-8]
        seq, _, seed = b.partition("_s")
        if seq == "bear49": seq = "bear"
        if seq in PROMPTS: gids.append((seq, seed or "orig", gp))
    write(os.path.join(args.res, "r2_auroc.csv"), auroc_rows(gids))


if __name__ == "__main__":
    main()
