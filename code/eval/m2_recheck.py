# M2 AUROC recheck: GT/prior on the same 720x480 centre-crop grid as the input (x 67:787), vs original full-frame resize.
import os, csv, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
GH,GW,MH,MW=30,45,60,90
SEQS="soccerball car-turn rollerblade crossing soapbox drift-chicane horsejump-high paragliding".split()
GID="<FADE>/saig_out"; ANN="<DATA>/DAVIS/Annotations/480p"
exec(open("<REPO>/code/eval/m2_auroc.py").read().split("rows=[]")[0])  # reuse auc, gmap, gt, cg unchanged
def gt_crop(p):
    im=Image.open(p); a=np.asarray(im)
    if a.ndim==3: a=a[...,0]
    b=(a>0).astype(np.uint8)[:, 67:787]
    assert b.shape==(480,720), b.shape
    return np.asarray(Image.fromarray(b).resize((MW,MH),Image.NEAREST))>=1
def off(m):
    ys,xs=np.nonzero(m); return float(np.hypot(ys.mean()-(MH-1)/2.0, xs.mean()-(MW-1)/2.0)) if ys.size else float("nan")
rows=[]
for s in SEQS:
    g=gmap(os.path.join(GID,"%s_gid.npy"%s)); ap=os.path.join(ANN,s,"00000.png")
    mf, mc = gt(ap), gt_crop(ap)
    rows.append(dict(seq=s, offset_full=off(mf), auroc_gid_full=auc(g,mf), auroc_prior_full=auc(cg(),mf),
                     offset_crop=off(mc), fg_lost_by_crop=1-float(mc.sum())/max(1,float(mf.sum())) if False else None,
                     auroc_gid_crop=auc(g,mc), auroc_prior_crop=auc(cg(),mc)))
# foreground fraction cut away by the crop (full-res pixels)
for r in rows:
    im=np.asarray(Image.open(os.path.join(ANN,r["seq"],"00000.png"))); im=im[...,0] if im.ndim==3 else im
    fg=im>0; r["fg_lost_by_crop"]=1-float(fg[:,67:787].sum())/float(fg.sum())
rng=np.random.default_rng(0)
def ci(v):
    v=np.asarray(v); b=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
    from scipy import stats
    t=stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return v.mean(), np.percentile(b,2.5), np.percentile(b,97.5), v.mean()-t, v.mean()+t
with open("<OUT>/results2/m2_recheck.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
for r in rows: print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
for tag in ("full","crop"):
    for name,v in (("gid",[r["auroc_gid_"+tag] for r in rows]),("prior",[r["auroc_prior_"+tag] for r in rows]),
                   ("margin",[r["auroc_gid_"+tag]-r["auroc_prior_"+tag] for r in rows])):
        m,bl,bh,tl,th=ci(v); print(f"{tag:4s} {name:6s} mean={m:+.4f} boot95=[{bl:+.4f},{bh:+.4f}] t95=[{tl:+.4f},{th:+.4f}]")
    print(tag,"offset range %.2f-%.2f"%(min(r["offset_"+tag] for r in rows),max(r["offset_"+tag] for r in rows)))
