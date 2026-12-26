# SAIG SPIC R7/R7b analyses (CPU, existing data only); cells in run order
# %%
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
seqs=["bear","camel","cows","dog","elephant","flamingo","goat","rhino"]
b0=[0.128,0.390,0.358,0.433,0.362,0.785,0.474,0.767]
gate=[0.925,0.920,0.905,0.754,0.836,0.930,0.736,0.868]
cen=[0.738,0.818,0.886,0.679,0.722,0.905,0.663,0.876]
arr=np.array([b0,cen,gate])
print(arr.mean(1).round(3))
ci={"B0":(0.326,0.603),"cen":(0.723,0.848),"gate":(0.806,0.906)}  # bootstrap CIs reported in Table S18 note
fig,ax=plt.subplots(figsize=(3.5,2.9))
x=[0,1,2]
for j in range(8): ax.plot(x,arr[:,j],color="0.65",lw=0.8,marker="o",ms=2.5,zorder=1)
m=arr.mean(1); lo=[ci["B0"][0],ci["cen"][0],ci["gate"][0]]; hi=[ci["B0"][1],ci["cen"][1],ci["gate"][1]]
ax.errorbar(x,m,yerr=[m-np.array(lo),np.array(hi)-m],color="k",lw=2,marker="o",ms=5,capsize=3,zorder=3)
ax.set_xticks(x); ax.set_xticklabels(["B0\n(external mask)","Prior gate\n(centered Gaussian)","Attention gate\n(first-frame mass)"],fontsize=8)
ax.set_ylabel("ID-S (DINOv2 CLS cosine)"); ax.set_ylim(0,1.0); ax.set_xlim(-0.3,2.3)
for s in ["top","right"]: ax.spines[s].set_visible(False)
fig.tight_layout()
os.makedirs("spic_figs",exist_ok=True)
# Shows: ID-S by arm: per-sequence lines (n=8) plus mean with 95% CI; means B0 0.462, prior gate 0.786, attention gate 0.859.
# Methods:
# 1. Per-sequence 13-frame mean ID-S of the three FADE arms, taken from the result package (Table S18 of the R5c report).
# 2. Gray lines join the three arms of one sequence; black line is the mean over the 8 sequences.
# 3. Error bars are the sequence-paired percentile bootstrap 95% CIs (B = 20,000) reported with that table.
fig.savefig("spic_figs/Figure4_IDS.pdf"); fig.savefig(os.environ.get("CS_WORKDIR",".")+"/.cache_ids.png",dpi=150)
plt.close(fig)

# %%
fig,ax=plt.subplots(figsize=(3.6,2.9))
for j in range(8): ax.plot(x,arr[:,j],color="0.65",lw=0.8,marker="o",ms=2.5,zorder=1)
ax.errorbar(x,m,yerr=[m-np.array(lo),np.array(hi)-m],color="k",lw=2,marker="o",ms=5,capsize=3,zorder=3)
ax.set_xticks(x); ax.set_xticklabels(["B0\n(external\nmask)","Prior gate\n(centered\nGaussian)","Attention\ngate"],fontsize=8)
ax.set_ylabel("ID-S (DINOv2 CLS cosine)"); ax.set_ylim(0,1.0); ax.set_xlim(-0.3,2.3)
for s in ["top","right"]: ax.spines[s].set_visible(False)
fig.tight_layout()
# Shows: ID-S by arm: per-sequence lines (n=8) plus mean with 95% CI; means B0 0.462, prior gate 0.786, attention gate 0.859.
# Changed: shorter tick labels so they no longer overlap.
# Methods:
# 1. Per-sequence 13-frame mean ID-S of the three FADE arms, taken from the result package (Table S18 of the R5c report).
# 2. Gray lines join the three arms of one sequence; black line is the mean over the 8 sequences.
# 3. Error bars are the sequence-paired percentile bootstrap 95% CIs (B = 20,000) reported with that table.
fig.savefig("spic_figs/Figure4_IDS.pdf"); fig.savefig(os.environ.get("CS_WORKDIR",".")+"/.cache_ids.png",dpi=150)
plt.close(fig)

# %%
import os, tarfile, numpy as np, glob
W=os.environ.get('CS_WORKDIR','.'); C=f"{W}/.cache/bundle"; os.makedirs(C,exist_ok=True)
if not os.path.exists(f"{C}/saig_results_v2.0"):
    with tarfile.open("saig_results_v2.0.tgz") as t:
        t.extractall(C, members=[m for m in t.getmembers() if not m.name.endswith('.mp4')], filter="data")
B=f"{C}/saig_results_v2.0"
print(sorted(os.listdir(B)))
for d in sorted(os.listdir(B)):
    p=f"{B}/{d}"
    if os.path.isdir(p): fs=sorted(os.listdir(p)); print(d,len(fs),fs[:12])
z=np.load(f"{B}/wan_maps/camel_maps.npz")
for k in z.files: print(k, z[k].shape, z[k].dtype)

# %%
import pandas as pd
B=f"{C}/saig_results_v2.0"
for f in sorted(glob.glob(f"{B}/wan_maps/*.npz")):
    z=np.load(f); extra=[k for k in z.files if '|' not in k]; print(os.path.basename(f), len(z.files), extra)
T=pd.read_csv("data/spic_analysis/r5_position_table.csv"); print(T.to_string())
print(open(f"{B}/metrics/auroc_gid.csv").read()[:600])

# %%
from scipy import stats
T=T.set_index("seq")
def gauss(h,w):
    s=0.25*min(h,w); yy,xx=np.mgrid[0:h,0:w]; return np.exp(-(((yy-(h-1)/2)**2+((xx-(w-1)/2)**2))/(2*s*s)))
def top_centroid(m,q=0.9,sx=1.0,sy=1.0):
    h,w=m.shape; thr=np.quantile(m,q); yy,xx=np.nonzero(m>=thr)
    cy,cx=yy.mean(),xx.mean(); return np.hypot((cy-(h-1)/2)*sy,(cx-(w-1)/2)*sx)
rows=[]
for seq in T.index:
    z=np.load(f"{B}/wan_maps/{seq}_maps.npz")
    for name,key in [("wan_R1","0.9|2+3|R1_mass_U"),("wan_R2","0.7|6|R2_text_C")]:
        m=z[key].astype(float); h,w=m.shape
        G=gauss(h,w)
        # express centroid distance in pixels of the 60x90 reference grid used for subject offsets: wan map is 30x52 over 60x104
        sy=60/h; sx=(60/h)*(90/104)  # rows -> 60-grid; columns: scale to 60x104 then horizontal squeeze to 90 wide
        rows.append(dict(seq=seq,src=name,set=T.loc[seq,"set"],offset=T.loc[seq,"offset"],
                         map_offset=top_centroid(m,0.9,sx,sy),r_prior=stats.pearsonr(m.ravel(),G.ravel())[0]))
for seq in [s for s in T.index if T.loc[s,"set"]=="main"]:
    m=np.load(f"{B}/saig_out/{seq}_gid.npy").astype(float).squeeze()
    if m.ndim>2: m=m.reshape(-1,*m.shape[-2:]).mean(0)
    h,w=m.shape; G=gauss(h,w)
    rows.append(dict(seq=seq,src="cog_gate",set="main",offset=T.loc[seq,"offset"],map_offset=top_centroid(m,0.9,90/w*60/60*1.0 if False else 90/w,60/h),r_prior=stats.pearsonr(m.ravel(),G.ravel())[0]))
D=pd.DataFrame(rows)
print(np.load(f"{B}/saig_out/camel_gid.npy").shape)
summ=[]
for src,d in D.groupby("src"):
    rho,p=stats.spearmanr(d.offset,d.map_offset); b,a=np.polyfit(d.offset,d.map_offset,1)
    summ.append(dict(src=src,n=len(d),rho_mapoff_vs_suboff=round(rho,3),p=round(p,4),slope=round(b,3),
                     mean_r_prior_main=round(d[d.set=="main"].r_prior.mean(),3),mean_r_prior_off=round(d[d.set=="off"].r_prior.mean(),3) if (d.set=="off").any() else np.nan,
                     mean_mapoff_main=round(d[d.set=="main"].map_offset.mean(),1),mean_mapoff_off=round(d[d.set=="off"].map_offset.mean(),1) if (d.set=="off").any() else np.nan))
S=pd.DataFrame(summ); print(S.to_string(index=False)); print(D.round(3).to_string())

# %%
D=D[D.src!="cog_gate"].copy(); rows=[]
for seq in [s for s in T.index if T.loc[s,"set"]=="main"]:
    a=np.load(f"{B}/saig_out/{seq}_gid.npy").astype(float)
    m=a.reshape(a.shape[0],30,45).mean(0); h,w=m.shape; G=gauss(h,w)
    rows.append(dict(seq=seq,src="cog_gate",set="main",offset=T.loc[seq,"offset"],map_offset=top_centroid(m,0.9,90/w,60/h),r_prior=stats.pearsonr(m.ravel(),G.ravel())[0]))
D=pd.concat([D,pd.DataFrame(rows)],ignore_index=True)
summ=[]
for src,d in D.groupby("src"):
    rho,p=stats.spearmanr(d.offset,d.map_offset); b,a_=np.polyfit(d.offset,d.map_offset,1)
    rp=stats.spearmanr(d.offset,d.r_prior)
    summ.append(dict(src=src,n=len(d),rho=round(rho,3),p=round(p,4),slope=round(b,3),
        r_prior_main=round(d[d.set=="main"].r_prior.mean(),3),r_prior_off=round(d[d.set=="off"].r_prior.mean(),3) if (d.set=="off").any() else np.nan,
        mapoff_main=round(d[d.set=="main"].map_offset.mean(),1),mapoff_off=round(d[d.set=="off"].map_offset.mean(),1) if (d.set=="off").any() else np.nan,
        rho_rprior_vs_off=round(rp[0],3),p_rprior=round(rp[1],4)))
S=pd.DataFrame(summ); print(S.to_string(index=False)); print(D[D.src=="cog_gate"].round(3).to_string())
# sensitivity to the top-quantile choice
for q in [0.8,0.9,0.95]:
    out=[]
    for src in ["wan_R1","wan_R2"]:
        v=[]
        for seq in T.index:
            z=np.load(f"{B}/wan_maps/{seq}_maps.npz"); key={"wan_R1":"0.9|2+3|R1_mass_U","wan_R2":"0.7|6|R2_text_C"}[src]
            m=z[key].astype(float); h,w=m.shape; v.append(top_centroid(m,q,(60/h)*(90/104),60/h))
        out.append((src,round(stats.spearmanr(T.offset,v)[0],3),round(stats.spearmanr(T.offset,v)[1],4)))
    print(q,out)

# %%
Tr=T.reset_index()
pairs=[("wan_R2","wan_prior"),("wan_R1","wan_prior"),("cog_gate","cog_prior")]
def cross_ls(d,s,p):
    y=d[s]-d[p]; b,a=np.polyfit(d.offset,y,1); return -a/b, b
rng=np.random.default_rng(20261220); res=[]
for s,p in pairs:
    x0,b0=cross_ls(Tr,s,p)
    loo=[cross_ls(Tr.drop(i),s,p)[0] for i in Tr.index]
    y=Tr[s]-Tr[p]; ts=stats.theilslopes(y,Tr.offset); x_ts=-ts.intercept/ts.slope
    # permutation test of the margin-vs-offset slope (offsets shuffled across sequences)
    perm=np.array([np.polyfit(rng.permutation(Tr.offset.values),y,1)[0] for _ in range(20000)])
    p_perm=(np.sum(np.abs(perm)>=abs(b0))+1)/(len(perm)+1)
    # Wan-only within-set check: crossover from off-center set alone
    res.append(dict(source=s,d_ls=round(x0,1),loo_min=round(min(loo),1),loo_max=round(max(loo),1),
                    d_theilsen=round(x_ts,1),margin_slope=round(b0,4),p_perm_slope=round(p_perm,4),
                    d_frac_halfdiag=round(x0/np.hypot(30,45),3)))
R=pd.DataFrame(res); print(R.to_string(index=False)); print("half-diagonal of 60x90 grid (px):",round(np.hypot(30,45),1))
os.makedirs("spic_r7b",exist_ok=True); R.to_csv("spic_r7b/crossover_robustness.csv",index=False)
D.round(4).to_csv("spic_r7b/map_prior_decoupling_per_sequence.csv",index=False)
dec=[]
for src,d in D.groupby("src"):
    rp=stats.spearmanr(d.offset,d.r_prior); dec.append(dict(source=src,n=len(d),mean_r_centered=round(d[d.set=="main"].r_prior.mean(),3),
        mean_r_offcenter=round(d[d.set=="off"].r_prior.mean(),3) if (d.set=="off").any() else np.nan,spearman_rho=round(rp[0],3),p=round(rp[1],4)))
DEC=pd.DataFrame(dec); print(DEC.to_string(index=False)); DEC.to_csv("spic_r7b/map_prior_decoupling_summary.csv",index=False)

# %%
A=pd.read_csv(f"{B}/metrics/auroc_gid.csv").set_index("seq")
M=Tr[Tr.set=="main"].set_index("seq").join(A[["obj_ratio"]])
for col in ["cog_gate","cog_prior","wan_R2","wan_R1"]:
    r=stats.spearmanr(M.obj_ratio,M[col]); print(col, round(r[0],3), round(r[1],4))
r=stats.spearmanr(M.obj_ratio,M.cog_gate-M.cog_prior); print("margin",round(r[0],3),round(r[1],4)); print(M.obj_ratio.round(3).to_dict())
print(stats.spearmanr(M.obj_ratio,M.offset))

# %%
import os,glob
print('T' in globals(), 'B' in globals())