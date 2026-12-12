import os, re, glob, csv
import numpy as np, torch
from PIL import Image
GH,GW,MH,MW,TPF=30,45,60,90,1350
QK="<HOME>/qk_all"; ANN="<DATA>/DAVIS/Annotations/480p"; SEQS=["camel","dog","flamingo"]
def auc(s,p):
    s=np.asarray(s,float).ravel(); p=np.asarray(p,bool).ravel()
    n=s.size; npos=int(p.sum()); nneg=n-npos
    if npos==0 or nneg==0: return float('nan')
    o=np.argsort(s,kind='mergesort'); ss=s[o]; r=np.empty(n); i=0
    while i<n:
        j=i
        while j+1<n and ss[j+1]==ss[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0+1.0; i=j+1
    return float((r[p].sum()-npos*(npos+1)/2.0)/(npos*nneg))
def gt(seq):
    a=np.asarray(Image.open(os.path.join(ANN,seq,"00000.png")))
    if a.ndim==3: a=a[...,0]
    mx=int(a.max()) if a.size else 0
    b=np.zeros(a.shape,np.uint8) if mx==0 else (a>=(1 if mx<=1 else 128)).astype(np.uint8)
    return np.asarray(Image.fromarray(b).resize((MW,MH),Image.NEAREST))>=1
def cg():
    y=np.linspace(-1,1,MH)[:,None]; x=np.linspace(-1,1,MW)[None,:]
    return np.exp(-(x**2+y**2)/(2*0.25**2))

def as_shd(t):
    if t.ndim==4:
        b,h,s,d=t.shape; return t.reshape(b,h,s,d)[0].swapaxes(0,1).reshape(s,h,d)
    if t.ndim==3: return t
    return t.reshape(t.shape[0],1,t.shape[1])

def mass(q,k,scale,PBLK=512):
    S,H,d=q.shape; dev="cuda" if torch.cuda.is_available() else "cpu"
    acc=torch.zeros(S,device=dev)
    for h in range(H):
        qh=q[:,h,:].float().to(dev); kh=k[:,h,:].float().to(dev)
        for i in range(0,S,PBLK):
            j=min(i+PBLK,S); s=(qh[i:j]@kh.t())*scale
            s=s-s.max(dim=1,keepdim=True).values; e=torch.exp(s)
            acc[i:j]+= e[:,:TPF].sum(dim=1)/e.sum(dim=1).clamp_min(1e-20)
    return acc/H

rows=[]
for seq in SEQS:
    m=gt(seq); prior=auc(cg(),m)
    for p in sorted(glob.glob(os.path.join(QK,"%s_L*.pt"%seq))):
        li=int(re.search(r"_L(\d+)\.pt$",p).group(1))
        d=torch.load(p,map_location="cpu")
        q=as_shd(d["q"]).float(); k=as_shd(d["k"]).float()
        S=q.shape[0]; frames=S//TPF; pfx=S-frames*TPF
        qi=q[pfx:]; ki=k[pfx:]
        mm=mass(qi,ki,1.0/(qi.shape[-1]**0.5))
        g=mm.reshape(frames,TPF).mean(dim=0).cpu().numpy().reshape(GH,GW)
        g=np.repeat(np.repeat(g,MH//GH,0),MW//GW,1)
        rows.append(dict(seq=seq, layer=li, auroc=auc(g,m), prior=prior))
rows.sort(key=lambda r:(r["seq"],r["layer"]))
with open("<OUT>/logs/m1_layers.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
print(f"{'seq':9s} {'layer':>5s} {'AUROC':>7s} {'prior':>7s}")
for r in rows: print(f"{r['seq']:9s} {r['layer']:5d} {r['auroc']:7.4f} {r['prior']:7.4f}")
import collections
by=collections.defaultdict(list)
for r in rows: by[r["layer"]].append(r["auroc"])
print("\nper-layer mean:")
for L in sorted(by): print(f"  L{L:02d} {np.mean(by[L]):.4f}")
bands={"(im) 0-3":range(0,4), "(mid) 4-20":range(4,21), "(late) 21-41":range(21,42)}
print("\nper-band mean:")
for name,rg in bands.items():
    v=[np.mean(by[L]) for L in rg if L in by]
    if v: print(f"  {name:14s} {np.mean(v):.4f}  (layers={sorted(L for L in rg if L in by)})")
