"""SAIG FREEZE_v3: Wan2.1-T2V-1.3B attention read-outs vs centred prior (gate metric only).

python wan_gate.py --seq camel --set main --out /workspace/saig_wan/out
Writes <out>/<seq>.csv (one row per sigma x layer x read-out) and <out>/<seq>_maps.npz.
"""
import argparse, csv, json, os, sys, time
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, "FREEZE_v3.json")))
MH, MW = 60, 104          # AUROC grid
GH, GW = 30, 52           # Wan token grid for 480x832
H_IN, W_IN = 480, 832
SEED = 20261121


def auc(s, p):  # identical to v1 (m2_auroc.py)
    s = np.asarray(s, float).ravel(); p = np.asarray(p, bool).ravel()
    n = s.size; npos = int(p.sum()); nneg = n - npos
    if npos == 0 or nneg == 0: return float("nan")
    o = np.argsort(s, kind="mergesort"); ss = s[o]; r = np.empty(n); i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0; i = j + 1
    return float((r[p].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def prior():
    y = np.linspace(-1, 1, MH)[:, None]; x = np.linspace(-1, 1, MW)[None, :]
    return np.exp(-(x ** 2 + y ** 2) / (2 * 0.25 ** 2))


def gt(ann_dir, seq):
    a = np.asarray(Image.open(os.path.join(ann_dir, seq, "00000.png")))
    if a.ndim == 3: a = a[..., 0]
    b = (a > 0).astype(np.uint8)
    return np.asarray(Image.fromarray(b).resize((MW, MH), Image.NEAREST)) >= 1


def tok_map(v):
    m = np.asarray(v, float).reshape(GH, GW)
    return np.repeat(np.repeat(m, MH // GH, 0), MW // GW, 1)


def iou_mean_thr(m, g):
    b = m > m.mean()
    u = np.logical_or(b, g).sum()
    return float(np.logical_and(b, g).sum() / u) if u else float("nan")


# ---------------- attention capture ----------------
class Cap:
    def __init__(self):
        self.layer = None; self.kind = None; self.T = None; self.HW = None
        self.noun_pos = None; self.want_text = False
        self.out = {}      # (kind, layer) -> (S,) float32 cpu

    @torch.no_grad()
    def reduce(self, q, k):
        # q,k: (B,S,H,D) after norm + RoPE (diffusers dispatch layout)
        q = q[0].float(); k = k[0].float()
        S, H, D = q.shape
        scale = 1.0 / (D ** 0.5)
        acc = torch.zeros(S, device=q.device)
        if self.kind == "self":
            f0 = self.HW
            for h in range(H):
                kh = k[:, h, :]
                for i in range(0, S, 2048):
                    s = (q[i:i + 2048, h, :] @ kh.t()) * scale
                    p = torch.softmax(s, dim=1)
                    acc[i:i + 2048] += p[:, :f0].sum(1)
        else:
            pos = torch.as_tensor(self.noun_pos, device=q.device)
            for h in range(H):
                s = (q[:, h, :] @ k[:, h, :].t()) * scale
                p = torch.softmax(s, dim=1)
                acc += p[:, pos].sum(1)
        return (acc / H).cpu()


CAP = Cap()


def install(transformer):
    from diffusers.models.transformers import transformer_wan as tw
    orig = tw.dispatch_attention_fn

    def wrapped(query, key, value, *a, **kw):
        if CAP.layer is not None and CAP.kind is not None:
            if CAP.kind == "self" or CAP.want_text:
                CAP.out[(CAP.kind, CAP.layer)] = CAP.reduce(query, key)
        return orig(query, key, value, *a, **kw)
    tw.dispatch_attention_fn = wrapped

    for li, blk in enumerate(transformer.blocks):
        def pre1(mod, args, li=li): CAP.layer, CAP.kind = li, "self"
        def pre2(mod, args, li=li): CAP.layer, CAP.kind = li, "text"
        def post(mod, args, out): CAP.kind = None
        blk.attn1.register_forward_pre_hook(pre1); blk.attn1.register_forward_hook(post)
        blk.attn2.register_forward_pre_hook(pre2); blk.attn2.register_forward_hook(post)
    return len(transformer.blocks)


def noun_positions(tokenizer, noun):
    full = tokenizer("a " + noun, add_special_tokens=True).input_ids
    head = tokenizer("a", add_special_tokens=True).input_ids
    eos = tokenizer.eos_token_id
    n_a = len([t for t in head if t != eos])
    pos = [i for i in range(n_a, len(full)) if full[i] != eos]
    assert full[:n_a] == head[:n_a] and pos, (full, head)
    return pos


def run_pass(transformer, x, sigma, emb):
    CAP.out = {}
    t = torch.tensor([1000.0 * sigma], device=x.device, dtype=x.dtype)
    transformer(hidden_states=x, timestep=t, encoder_hidden_states=emb, return_dict=False)
    CAP.layer = CAP.kind = None
    return dict(CAP.out)


def load_video(img_dir, seq):
    fs = sorted(f for f in os.listdir(os.path.join(img_dir, seq)) if f.endswith(".jpg"))
    n = min(49, len(fs)); n = ((n - 1) // 4) * 4 + 1
    fr = [np.asarray(Image.open(os.path.join(img_dir, seq, f)).convert("RGB").resize((W_IN, H_IN), Image.BICUBIC)) for f in fs[:n]]
    v = torch.from_numpy(np.stack(fr)).float() / 127.5 - 1.0          # (N,H,W,3)
    return v.permute(3, 0, 1, 2).unsqueeze(0), n                        # (1,3,N,H,W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--model", default=os.environ.get("WAN_MODEL", "/workspace/saig_wan/Wan2.1-T2V-1.3B-Diffusers"))
    ap.add_argument("--davis", default=os.environ.get("DAVIS_ROOT", "/workspace/saig_wan/DAVIS"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev, dt = "cuda", torch.bfloat16
    from diffusers import AutoencoderKLWan, WanPipeline
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=dt).to(dev)
    tr = pipe.transformer.eval()
    nl = install(tr)
    t0 = time.time()

    video, n = load_video(os.path.join(args.davis, "JPEGImages/480p"), args.seq)
    with torch.no_grad():
        z = vae.encode(video.to(dev, torch.float32)).latent_dist.mode()
        zm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
        zs = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
        x0 = ((z - zm) / zs).to(dt)
    T = x0.shape[2]; CAP.T = T; CAP.HW = (x0.shape[3] // 2) * (x0.shape[4] // 2)
    assert CAP.HW == GH * GW, (x0.shape, CAP.HW)
    g = torch.Generator("cpu").manual_seed(SEED)
    eps = torch.randn(x0.shape, generator=g, dtype=torch.float32).to(dev, dt)

    noun = FZ["nouns"][args.seq]
    CAP.noun_pos = noun_positions(pipe.tokenizer, noun)
    with torch.no_grad():
        emb_u, _ = pipe.encode_prompt("", do_classifier_free_guidance=False, max_sequence_length=512, device=dev, dtype=dt)
        emb_c, _ = pipe.encode_prompt("a " + noun, do_classifier_free_guidance=False, max_sequence_length=512, device=dev, dtype=dt)
    print("SEQ", args.seq, "frames", n, "latent", tuple(x0.shape), "noun", noun, "pos", CAP.noun_pos, "layers", nl, flush=True)

    G = gt(os.path.join(args.davis, "Annotations/480p"), args.seq); P = prior()
    a_pr = auc(P, G); iou_pr = iou_mean_thr(P, G)
    rows, maps = [], {}
    for sigma in FZ["where"]["sigmas"]:
        xs = (1 - sigma) * x0 + sigma * eps
        with torch.no_grad():
            CAP.want_text = False; ou = run_pass(tr, xs, sigma, emb_u)
            CAP.want_text = True;  oc = run_pass(tr, xs, sigma, emb_c)
        assert len([k for k in ou if k[0] == "self"]) == nl and len([k for k in oc if k[0] == "text"]) == nl
        sets = {"R1_mass_U": {l: ou[("self", l)] for l in range(nl)},
                "R1_mass_C": {l: oc[("self", l)] for l in range(nl)},
                "R2_text_C": {l: oc[("text", l)] for l in range(nl)}}
        for ro, d in sets.items():
            cells = {str(l): v for l, v in d.items()}
            cells["2+3"] = (d[2] + d[3]) / 2
            for lk, v in cells.items():
                m = tok_map(v.numpy().reshape(T, GH * GW).mean(0))
                a = auc(m, G)
                rows.append(dict(seq=args.seq, set=args.set, frames=n, sigma=sigma, layer=lk, readout=ro,
                                 auroc=round(a, 4), prior=round(a_pr, 4), margin=round(a - a_pr, 4),
                                 iou_meanthr=round(iou_mean_thr(m, G), 4), iou_prior=round(iou_pr, 4)))
                maps["%s|%s|%s" % (sigma, lk, ro)] = m[::2, ::2].astype(np.float32)
        r = [x for x in rows if x["sigma"] == sigma and x["layer"] == "2+3" and x["readout"] == "R1_mass_U"][0]
        print("SIGMA %.1f R1_mass_U L2+3 AUROC %.4f prior %.4f | best cell %.4f" % (
            sigma, r["auroc"], a_pr, max(x["auroc"] for x in rows if x["sigma"] == sigma)), flush=True)
    with open(os.path.join(args.out, args.seq + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(args.out, args.seq + "_maps.npz"), **maps)
    print("DONE", args.seq, len(rows), "rows", "%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
