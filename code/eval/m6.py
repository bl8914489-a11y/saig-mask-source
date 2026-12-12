import os, csv, subprocess, tempfile, sys, traceback
import numpy as np
from PIL import Image

SEQS = ["bear","camel","cows","dog","elephant","flamingo","goat","rhino"]
PROMPTS = {'bear':('bear','panda'),'camel':('camel','horse'),'cows':('cow','zebra'),'dog':('dog','wolf'),
           'elephant':('elephant','rhinoceros'),'flamingo':('flamingo','swan'),'goat':('goat','sheep'),
           'rhino':('rhinoceros','hippopotamus')}
ARMS = [('B0','b0'),('gate','b1'),('centre','b1c')]
ANN = "<DATA>/DAVIS/Annotations/480p"
OUT = "<OUT>/output"
K = 13

def frames(video, dst):
    os.makedirs(dst, exist_ok=True)
    subprocess.run(["ffmpeg","-y","-loglevel","error","-i",video,os.path.join(dst,"%04d.png")],check=True)
    return [os.path.join(dst,f) for f in sorted(os.listdir(dst))]

def load_mask(p):
    a = np.asarray(Image.open(p))
    if a.ndim == 3: a = a[...,0]
    return a > 0

def bbox_pad(m, frac=0.1):
    ys,xs = np.nonzero(m)
    if ys.size == 0: return None
    y0,y1,x0,x1 = ys.min(),ys.max(),xs.min(),xs.max()
    py = int(frac*(y1-y0+1)); px = int(frac*(x1-x0+1))
    H,W = m.shape
    return (int(max(0,x0-px)), int(max(0,y0-py)), int(min(W,x1+px+1)), int(min(H,y1+py+1)))

def main():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    clipm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    clipp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    txt = {}
    for seq,(s,t) in PROMPTS.items():
        with torch.no_grad():
            e = clipm.get_text_features(**clipp(text=["a "+t], return_tensors="pt", padding=True)).float().numpy().ravel()
        txt[seq] = e/np.linalg.norm(e)
    def img_emb(im):
        with torch.no_grad():
            e = clipm.get_image_features(**clipp(images=im.convert("RGB"), return_tensors="pt")).float().numpy().ravel()
        return e/np.linalg.norm(e)

    rows_m6, rows_net = [], []
    tmp = tempfile.mkdtemp(prefix="m6_")
    for seq in SEQS:
        ann = os.path.join(ANN, seq)
        afiles = sorted(f for f in os.listdir(ann) if f.endswith(".png"))
        masks_all = [load_mask(os.path.join(ann, f)) for f in afiles]
        n_ann = len(masks_all)

        src_v = f"<FADE>/input/{seq}.mp4"
        src_files = frames(src_v, os.path.join(tmp, f"src_{seq}")) if os.path.exists(src_v) else []
        arm_files = {}
        for name, tag in ARMS:
            v = os.path.join(OUT, f"{tag}_{seq}.mp4")
            if os.path.exists(v):
                arm_files[name] = frames(v, os.path.join(tmp, f"{tag}_{seq}"))

        cand = [n_ann] + ([len(src_files)] if src_files else []) + [len(f) for f in arm_files.values()]
        N = min(cand)
        idx = np.linspace(0, N-1, min(K, N)).astype(int)
        t5 = np.linspace(0, N-1, 5).astype(int)
        masks = masks_all[:N]
        boxes = [bbox_pad(m) for m in masks]
        print(f"[{seq}] ann={n_ann} src={len(src_files)} arms={ {k:len(v) for k,v in arm_files.items()} } N={N}", flush=True)

        if src_files:
            sims = [float(img_emb(Image.open(src_files[i]).crop(boxes[i])) @ txt[seq]) for i in idx]
            rows_m6.append(dict(seq=seq, arm="source", crop_clip_target=float(np.mean(sims)), n=len(sims)))

        for name, files in arm_files.items():
            sims = [float(img_emb(Image.open(files[i]).crop(boxes[i])) @ txt[seq]) for i in idx]
            rows_m6.append(dict(seq=seq, arm=name, crop_clip_target=float(np.mean(sims)), n=len(sims)))
            if src_files:
                ins, outs = [], []
                for i in t5:
                    a = np.asarray(Image.open(src_files[i]).convert("L"), dtype=np.float64)
                    b = np.asarray(Image.open(files[i]).convert("L"), dtype=np.float64)
                    if a.shape != b.shape:
                        b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0])), dtype=np.float64)
                    d = np.abs(a-b); m = masks[i]
                    if m.shape != d.shape:
                        m = np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((d.shape[1],d.shape[0]), Image.NEAREST)) > 127
                    if m.sum() == 0 or (~m).sum() == 0: continue
                    ins.append(d[m].mean()); outs.append(d[~m].mean())
                if ins:
                    rows_net.append(dict(seq=seq, arm=name, inside=float(np.mean(ins)),
                                         outside=float(np.mean(outs)), net=float(np.mean(ins)-np.mean(outs))))

    os.makedirs("<OUT>/logs", exist_ok=True)
    for path, rows in (("<OUT>/logs/m6_crop_clip.csv", rows_m6), ("<OUT>/logs/netchange8.csv", rows_net)):
        if not rows: continue
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
            for r in rows: w.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
        print("wrote", path, len(rows), flush=True)

    print("\n== M6 subject-crop CLIP (cosine with target prompt) ==")
    for seq in SEQS:
        line = seq.ljust(10)
        for arm in ("source","B0","gate","centre"):
            r = next((x for x in rows_m6 if x["seq"]==seq and x["arm"]==arm), None)
            line += (f"{arm}={r['crop_clip_target']:.3f}  " if r else f"{arm}=--  ")
        print(line)
    for arm in ("source","B0","gate","centre"):
        v=[x["crop_clip_target"] for x in rows_m6 if x["arm"]==arm]
        if v: print(f"MEAN {arm:7s} {np.mean(v):.4f}  (n={len(v)})")
    print("\n== net change (gray levels, inside mask - outside mask) ==")
    for arm in ("B0","gate","centre"):
        sub=[x for x in rows_net if x["arm"]==arm]
        if sub:
            print(f"MEAN {arm:7s} net={np.mean([x['net'] for x in sub]):+.2f} inside={np.mean([x['inside'] for x in sub]):.2f} outside={np.mean([x['outside'] for x in sub]):.2f} n={len(sub)}")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
