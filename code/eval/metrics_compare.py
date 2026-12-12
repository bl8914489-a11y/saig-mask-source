"""Video-level identity and text metrics: ID-S / Sem-T for B0 vs SAIG gate vs centered-prior gate.

Definition (fixed before the runs):
  ID-S   identity similarity = DINOv2 CLS cosine between edited and source frame inside the subject region.
         The region is the DAVIS annotation box of that frame enlarged by 10%; per-frame values are averaged.
         Higher = subject identity closer to the source.
  Sem-T  text alignment = CLIP image-text cosine of the full edited frame with the target prompt;
         the score against the source prompt is reported as well.
  - Sampling: K = 13 evenly spaced frames (the number of latent frames).
  - Models: timm vit_base_patch14_dinov2.lvd142m (DINOv2); openai/clip-vit-base-patch32.
  - Runs on CPU.
"""
import argparse
import csv
import os
import subprocess
import tempfile
import math
from pathlib import Path

import numpy as np
from PIL import Image

K = 13
PROMPTS = {
    'bear': ('bear', 'panda'), 'camel': ('camel', 'horse'),
    'cows': ('cow', 'zebra'), 'dog': ('dog', 'wolf'),
    'elephant': ('elephant', 'rhinoceros'), 'flamingo': ('flamingo', 'swan'),
    'goat': ('goat', 'sheep'), 'rhino': ('rhinoceros', 'hippopotamus'),
}


def frames_of(video, tmpdir, tag):
    out = os.path.join(tmpdir, tag)
    os.makedirs(out, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video,
                    os.path.join(out, "%04d.png")], check=True)
    fs = sorted(os.listdir(out))
    return [os.path.join(out, f) for f in fs]


def load_gt_boxes(ann_dir, n_frames):
    """Per-frame subject box (DAVIS 0/1 palette annotation, bounding box of non-zero pixels)."""
    boxes = []
    files = [f'{i:05d}.png' for i in range(n_frames)]
    for f in files:
        a = np.asarray(Image.open(os.path.join(ann_dir, f)))
        if a.ndim == 3:
            a = a[..., 0]
        ys, xs = np.nonzero(a)
        if ys.size == 0:
            boxes.append(None)
            continue
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        pad_y = int(0.1 * (y1 - y0 + 1))
        pad_x = int(0.1 * (x1 - x0 + 1))
        boxes.append((max(0, x0 - pad_x), max(0, y0 - pad_y),
                      min(a.shape[1] - 1, x1 + pad_x), min(a.shape[0] - 1, y1 + pad_y)))
    return boxes


def crop(img, box, reference_size=None):
    x0, y0, x1, y1 = box
    rw, rh = reference_size or img.size
    left = max(0, math.floor(x0 * img.width / rw))
    top = max(0, math.floor(y0 * img.height / rh))
    right = min(img.width, math.ceil((x1 + 1) * img.width / rw))
    bottom = min(img.height, math.ceil((y1 + 1) * img.height / rh))
    if right <= left or bottom <= top:
        raise ValueError('Empty subject crop')
    return img.crop((left, top, right, bottom))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="bear")
    ap.add_argument("--src")
    ap.add_argument("--ann")
    ap.add_argument("--videos", nargs="+", required=True,
                    help="name=path pairs, e.g. b0=<FADE>/output/b0_bear.mp4")
    ap.add_argument('--target')
    ap.add_argument('--init')
    ap.add_argument('--out')
    ap.add_argument('--expected-frames', type=int, default=49)
    args = ap.parse_args(argv)
    if args.seq not in PROMPTS:
        ap.error('Unknown sequence; provide a registered experiment sequence')
    subject, target = PROMPTS[args.seq]
    args.src = args.src or f'<FADE>/input/{args.seq}.mp4'
    args.ann = args.ann or f'<DATA>/DAVIS/Annotations/480p/{args.seq}'
    args.init = args.init or 'a ' + subject
    args.target = args.target or 'a ' + target
    args.out = args.out or ('<OUT>/logs/metrics_pilot.csv' if args.seq == 'bear'
                            else f'<OUT>/logs/metrics_{args.seq}.csv')
    return args


def write_results(path, rows):
    if not rows:
        raise ValueError('No metric rows')
    for row in rows:
        if row['n'] != K or not all(math.isfinite(row[k]) for k in ('ID_S', 'Sem_T_target', 'Sem_T_init')):
            raise ValueError('Incomplete or nonfinite metrics')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix='mcmp_') as tmp:
        return calculate(args, tmp)


def calculate(args, tmp):
    import torch

    dev = "cpu"
    import timm
    from transformers import CLIPModel, CLIPProcessor

    dino = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True).eval().to(dev)
    dcfg = timm.data.resolve_data_config({}, model=dino)
    dtf = timm.data.create_transform(**dcfg)
    clipm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(dev)
    clipp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    src_files = frames_of(args.src, tmp, "src")
    n = len(src_files)
    if n != args.expected_frames:
        raise ValueError(f'Expected {args.expected_frames} source frames, got {n}')
    boxes = load_gt_boxes(args.ann, n)
    idx = np.linspace(0, n - 1, min(K, n)).astype(int)
    if len(idx) != K or any(boxes[i] is None for i in idx):
        raise ValueError('Every sampled frame must have a valid subject annotation')
    reference_sizes = []
    for i in range(n):
        with Image.open(os.path.join(args.ann, f'{i:05d}.png')) as annotation:
            reference_sizes.append(annotation.size)

    def dino_feat(im):
        with torch.no_grad():
            t = dtf(im.convert("RGB")).unsqueeze(0).to(dev)
            return dino(t).float().cpu().numpy().ravel()

    with torch.no_grad():
        txt_t = clipp(text=[args.target, args.init], return_tensors="pt", padding=True).to(dev)
        tf = clipm.get_text_features(**txt_t).float().cpu().numpy()

    def clip_img(im):
        with torch.no_grad():
            inp = clipp(images=im.convert("RGB"), return_tensors="pt").to(dev)
            return clipm.get_image_features(**inp).float().cpu().numpy().ravel()

    rows = []
    arm_names = set()
    for spec in args.videos:
        name, path = spec.split("=", 1)
        if not name.replace('_', '').isalnum() or name == 'src' or name in arm_names:
            raise ValueError('Invalid or duplicate arm name')
        arm_names.add(name)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        vfiles = frames_of(path, tmp, name)
        if len(vfiles) != n:
            raise ValueError(f'{name}: frame count differs from source')
        ids, semt, seminit = [], [], []
        for i in idx:
            with Image.open(src_files[i]) as source_image, Image.open(vfiles[i]) as edited_image:
                src = source_image.convert('RGB')
                ed = edited_image.convert('RGB')
            box = boxes[i]
            a = dino_feat(crop(src, box, reference_sizes[i]))
            b = dino_feat(crop(ed, box, reference_sizes[i]))
            ids.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
            ei = clip_img(ed)
            ei = ei / (np.linalg.norm(ei) + 1e-12)
            semt.append(float(ei @ (tf[0] / (np.linalg.norm(tf[0]) + 1e-12))))
            seminit.append(float(ei @ (tf[1] / (np.linalg.norm(tf[1]) + 1e-12))))
        rows.append(dict(seq=args.seq, video=name, n=len(ids), init_prompt=args.init,
                         target_prompt=args.target, ID_S=float(np.mean(ids)) if ids else float("nan"),
                         Sem_T_target=float(np.mean(semt)) if semt else float("nan"),
                         Sem_T_init=float(np.mean(seminit)) if seminit else float("nan")))
        r = rows[-1]
        print("%-14s ID_S=%.4f  SemT(target)=%.4f  SemT(init)=%.4f  n=%d"
              % (name, r["ID_S"], r["Sem_T_target"], r["Sem_T_init"], r["n"]), flush=True)

    write_results(args.out, rows)
    print("RESULT: METRICS_DONE n=%d" % len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
