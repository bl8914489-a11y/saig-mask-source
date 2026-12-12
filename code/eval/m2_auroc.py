import os, csv
import numpy as np
from PIL import Image
GH,GW,MH,MW=30,45,60,90
SEQS="soccerball car-turn rollerblade crossing soapbox drift-chicane horsejump-high paragliding".split()
GID="<FADE>/saig_out"; ANN="<DATA>/DAVIS/Annotations/480p"
def auc(s,p):
    s=np.asarray(s,float).ravel(); p=np.asarray(p,bool).ravel()
    n=s.size; np_=int(p.sum()); nn=n-np_
    if np_==0 or nn==0: return float('nan')
    o=np.argsort(s,kind='mergesort'); ss=s[o]; r=np.empty(n); i=0
    while i<n:
        j=i
        while j+1<n and ss[j+1]==ss[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0+1.0; i=j+1
    return float((r[p].sum()-np_*(np_+1)/2.0)/(np_*nn))
def gmap(p):
    g=np.load(p); m=g.mean(axis=0).reshape(GH,GW)
    return np.repeat(np.repeat(m,MH//GH,0),MW//GW,1)
def gt(p):
    im=Image.open(p); a=np.asarray(im)
    if a.ndim==3: a=a[...,0]
    mx=int(a.max()) if a.size else 0
    if im.mode=='P':  # fix2 patch: DAVIS palette ids 1..K (multi-object) -> union of all objects
        b=(a>0).astype(np.uint8)
    else:
        b=np.zeros(a.shape,np.uint8) if mx==0 else (a>=(1 if mx<=1 else 128)).astype(np.uint8)
    return np.asarray(Image.fromarray(b).resize((MW,MH),Image.NEAREST))>=1
def cg():
    y=np.linspace(-1,1,MH)[:,None]; x=np.linspace(-1,1,MW)[None,:]
    return np.exp(-(x**2+y**2)/(2*0.25**2))
rows=[]
for s in SEQS:
    gp=os.path.join(GID,"%s_gid.npy"%s); ap=os.path.join(ANN,s,"00000.png")
    if not (os.path.exists(gp) and os.path.exists(ap)): print("MISS",s); continue
    m=gt(ap); off=float("nan")
    ys,xs=np.nonzero(np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((MW,MH),Image.NEAREST))>127)
    if ys.size: off=float(np.hypot(ys.mean()-(MH-1)/2.0, xs.mean()-(MW-1)/2.0))
    rows.append(dict(seq=s, offset=off, auroc_gid=auc(gmap(gp),m), auroc_prior=auc(cg(),m)))
with open("<OUT>/logs/m2_offcentre.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
print(f"{'seq':18s} {'offset':>7s} {'AUROC(g_id)':>11s} {'center_gauss':>9s} {'margin':>8s}")
for r in rows:
    print(f"{r['seq']:18s} {r['offset']:7.2f} {r['auroc_gid']:11.4f} {r['auroc_prior']:9.4f} {r['auroc_gid']-r['auroc_prior']:+8.4f}")
if rows:
    print("MEAN gid %.4f | prior %.4f | margin %+.4f" % (
        np.mean([r['auroc_gid'] for r in rows]), np.mean([r['auroc_prior'] for r in rows]),
        np.mean([r['auroc_gid']-r['auroc_prior'] for r in rows])))
