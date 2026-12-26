import os, tarfile, numpy as np, subprocess
W=os.environ.get('CS_WORKDIR','.'); C=f"{W}/.cache/bundle"; os.makedirs(C,exist_ok=True)
if not os.path.exists(f"{C}/saig_results_v2.0"):
    with tarfile.open("saig_results_v2.0.tgz") as t:
        t.extractall(C, members=[m for m in t.getmembers() if not m.name.endswith('.mp4')], filter="data")
B=f"{C}/saig_results_v2.0"
z=np.load(f"{B}/wan_maps/camel_maps.npz")
for k in z.files: print(k, z[k].shape, z[k].dtype)
for f in ["masks/gid_camel.npy","masks/gid_center.npy","saig_out/camel_gid.npy"]:
    a=np.load(f"{B}/{f}"); print(f,a.shape,a.dtype,float(a.min()),float(a.max()))
print(open(f"{B}/metrics/auroc_gid.csv").read()[:800])

# ----- cell -----
import pandas as pd, numpy as np
from scipy import stats
T=pd.read_csv("data/spic_analysis/r5_position_table.csv")
def fit(x,y): b,a=np.polyfit(x,y,1); return a,b
def cross(df,src,pri):
    a_s,b_s=fit(df.offset,df[src]); a_p,b_p=fit(df.offset,df[pri])
    return (a_p-a_s)/(b_s-b_p)
pairs=[("wan_R2","wan_prior"),("wan_R1","wan_prior"),("cog_gate","cog_prior")]
rng=np.random.default_rng(20261220); out=[]
for s,p in pairs:
    x0=cross(T,s,p); bs=[]
    for _ in range(20000):
        d=T.iloc[rng.integers(0,len(T),len(T))]
        if d.offset.nunique()<3: continue
        bs.append(cross(d,s,p))
    bs=np.array(bs); lo,hi=np.percentile(bs,[2.5,97.5])
    # fraction of bootstrap replicates in which a crossover inside the observed offset range exists
    inr=np.mean((bs>0)&(bs<T.offset.max()))
    out.append(dict(source=s,prior=p,crossover_px=round(x0,1),ci_lo=round(lo,1),ci_hi=round(hi,1),frac_in_range=round(inr,3)))
X=pd.DataFrame(out); print(X.to_string(index=False))
off=T[T.set=="off"]; main=T[T.set=="main"]
rows=[]
for nm,d in [("off",off),("main",main)]:
    for s,p in pairs:
        diff=d[s]-d[p]
        w=stats.wilcoxon(diff,alternative="two-sided",method="exact")
        sg=stats.binomtest(int((diff>0).sum()),len(diff),0.5)
        rows.append(dict(set=nm,cmp=f"{s}-{p}",n=len(d),mean_diff=round(diff.mean(),4),pos=int((diff>0).sum()),wilcoxon_p=round(w.pvalue,4),sign_p=round(sg.pvalue,4)))
P=pd.DataFrame(rows); print(P.to_string(index=False))
R5=pd.read_csv("data/spic_analysis/r5_paired_tests.csv")
from statsmodels.stats.multitest import multipletests
R5["holm_wilcoxon"]=multipletests(R5.wilcoxon_p,method="holm")[1].round(4)
print(R5[["name","wilcoxon_p","holm_wilcoxon"]].to_string(index=False))
os.makedirs("analysis_out",exist_ok=True)
X.to_csv("analysis_out/crossover_bootstrap.csv",index=False); P.to_csv("analysis_out/offcentre_paired.csv",index=False); R5.to_csv("analysis_out/paired_tests_holm.csv",index=False)

# ----- cell -----
print(T.groupby("set")[["offset","cog_gate","cog_prior","wan_prior","wan_R1","wan_R2"]].agg(["mean","min","max"]).round(3).T.to_string())

# ----- cell -----
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt, numpy as np, pandas as pd
T=pd.read_csv("data/spic_analysis/r5_position_table.csv")
X=pd.read_csv("analysis_out/crossover_bootstrap.csv")
apply_figure_style(sizes=(8,7,7))
src=[("cog_prior","Centered prior (CogVideoX grid)","#6B6B6B","s","-"),
     ("cog_gate","First-frame mass, CogVideoX-5b","#C2185B","o","--"),
     ("wan_R1","First-frame mass, Wan2.1","#E69F00","^",":"),
     ("wan_R2","Cross-attention to subject noun, Wan2.1","#0072B2","D","-")]
xs=np.linspace(0,45,100)
for s,*_ in src:
    b,a=np.polyfit(T.offset,T[s],1); print(s,"slope",round(b,4),"r",round(np.corrcoef(T.offset,T[s])[0,1],2))
# Shows: Position dependence: two scatter panels, subject offset across; (a) AUROC, (b) margin over centered prior, for the prior, first-frame mass on two backbones and Wan2.1 cross-attention. Prior slope -0.0155/px; cross-attention crosses the prior at 6.7 px (95% CI -1.2 to 13.3), first-frame mass at 41.1 and 43.4 px.
# Methods:
# 1. Per-sequence AUROC against the first-frame DAVIS subject mask for 16 sequences (8 near-center, 8 off-center), taken from the R5 position table.
# 2. Offset = distance of the subject-mask centroid from the frame center on the 60x90 grid.
# 3. Lines are least-squares fits of AUROC (a) and of margin over the same backbone's centered prior (b) on offset.
# 4. Crossover offset = offset where the fitted margin is zero; bar = percentile 95% interval from 20,000 bootstrap resamples of the 16 sequences (seed 20261220).
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,2.7))
for s,lab,c,m,ls in src:
    a1.scatter(T.offset,T[s],marker=m,s=16,color=c,facecolors="none" if s!="wan_R2" else c,lw=0.9,label=lab,zorder=3)
    b,a=np.polyfit(T.offset,T[s],1); a1.plot(xs,a+b*xs,ls=ls,color=c,lw=1.1)
a1.axhline(0.5,color="#BBBBBB",lw=0.6,zorder=0)
a1.set_xlabel("Subject offset from frame center (px)"); a1.set_ylabel("AUROC vs subject mask")
a1.set_title("The prior measures position; only cross-attention keeps up")
a1.set_ylim(0,1.02); a1.set_xlim(0,45)
pri={"cog_gate":"cog_prior","wan_R1":"wan_prior","wan_R2":"wan_prior"}
for s,lab,c,m,ls in src[1:]:
    mg=T[s]-T[pri[s]]
    a2.scatter(T.offset,mg,marker=m,s=16,color=c,facecolors="none" if s!="wan_R2" else c,lw=0.9,zorder=3)
    b,a=np.polyfit(T.offset,mg,1); a2.plot(xs,a+b*xs,ls=ls,color=c,lw=1.1)
r=X[X.source=="wan_R2"].iloc[0]
a2.plot([r.ci_lo,r.ci_hi],[-0.78,-0.78],color="#0072B2",lw=2,solid_capstyle="butt")
a2.plot([r.crossover_px],[-0.78],marker="|",color="#0072B2",ms=8)
a2.text(r.ci_hi+1,-0.78,f"cross-attention crossover {r.crossover_px:.1f} px",va="center",fontsize=7,color="#0072B2")
a2.axhline(0,color="black",lw=0.7); a2.axvline(T.offset.max(),color="#BBBBBB",lw=0.6,ls="--")
a2.text(T.offset.max()-0.8,0.42,"largest\nobserved\noffset",ha="right",va="top",fontsize=7,color="#6B6B6B")
a2.set_xlabel("Subject offset from frame center (px)"); a2.set_ylabel("Margin over centered prior")
a2.set_title("Margins cross zero at 6.7 px vs beyond 40 px")
a2.set_xlim(0,45); a2.set_ylim(-0.9,0.5)
h,l=a1.get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=2,bbox_to_anchor=(0.5,-0.13),fontsize=7)
panel_letter(a1,"a"); panel_letter(a2,"b")
fig.tight_layout()
os.makedirs("draft_figs",exist_ok=True)
fig.savefig("draft_figs/Fig2_position.pdf")
check_figure(fig,"draft_figs/Fig2_position.pdf",final_width_in=7.2,min_pt=7)
plt.close(fig)

# ----- cell -----
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
apply_figure_style(sizes=(8,7,7))
mgall=pd.concat([T[s]-T[pri[s]] for s in pri]); print("margin range",round(mgall.min(),3),round(mgall.max(),3))
# Shows: Position dependence: two scatter panels, subject offset across; (a) AUROC, (b) margin over centered prior, for the prior, first-frame mass on two backbones and Wan2.1 cross-attention. Prior slope -0.0155/px; cross-attention crosses the prior at 6.7 px (95% CI -1.2 to 13.3), first-frame mass at 41.1 and 43.4 px.
# Changed: shorter panel titles, wider limits, offset-range note moved off the fit lines.
# Methods:
# 1. Per-sequence AUROC against the first-frame DAVIS subject mask for 16 sequences (8 near-center, 8 off-center), taken from the R5 position table.
# 2. Offset = distance of the subject-mask centroid from the frame center on the 60x90 grid.
# 3. Lines are least-squares fits of AUROC (a) and of margin over the same backbone's centered prior (b) on offset.
# 4. Crossover offset = offset where the fitted margin is zero; bar = percentile 95% interval from 20,000 bootstrap resamples of the 16 sequences (seed 20261220).
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.1,2.8))
for s,lab,c,m,ls in src:
    a1.scatter(T.offset,T[s],marker=m,s=16,color=c,facecolors="none" if s!="wan_R2" else c,lw=0.9,label=lab,zorder=3)
    b,a=np.polyfit(T.offset,T[s],1); a1.plot(xs,a+b*xs,ls=ls,color=c,lw=1.1)
a1.axhline(0.5,color="#BBBBBB",lw=0.6,zorder=0)
a1.set_xlabel("Subject offset from frame center (px)"); a1.set_ylabel("AUROC vs subject mask")
a1.set_title("Prior falls with offset; cross-attention stays high")
a1.set_ylim(-0.04,1.06); a1.set_xlim(-1,46)
for s,lab,c,m,ls in src[1:]:
    mg=T[s]-T[pri[s]]
    a2.scatter(T.offset,mg,marker=m,s=16,color=c,facecolors="none" if s!="wan_R2" else c,lw=0.9,zorder=3)
    b,a=np.polyfit(T.offset,mg,1); a2.plot(xs,a+b*xs,ls=ls,color=c,lw=1.1)
a2.plot([r.ci_lo,r.ci_hi],[-0.86,-0.86],color="#0072B2",lw=2,solid_capstyle="butt")
a2.plot([r.crossover_px],[-0.86],marker="|",color="#0072B2",ms=8)
a2.text(r.ci_hi+1,-0.86,f"crossover {r.crossover_px:.1f} px (95% CI)",va="center",fontsize=7,color="#0072B2")
a2.axhline(0,color="black",lw=0.7); a2.axvline(T.offset.max(),color="#BBBBBB",lw=0.6,ls="--")
a2.text(T.offset.max()+0.6,-0.6,"largest\noffset",ha="left",va="center",fontsize=7,color="#6B6B6B")
a2.set_xlabel("Subject offset from frame center (px)"); a2.set_ylabel("Margin over centered prior")
a2.set_title("Only cross-attention crosses zero in range")
a2.set_xlim(-1,46); a2.set_ylim(-0.98,0.55)
h,l=a1.get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=2,bbox_to_anchor=(0.5,-0.14),fontsize=7)
panel_letter(a1,"a"); panel_letter(a2,"b")
fig.tight_layout(w_pad=2.5)
fig.savefig("draft_figs/Fig2_position.pdf")
check_figure(fig,"draft_figs/Fig2_position.pdf",final_width_in=7.2,min_pt=7)
plt.close(fig)

# ----- cell -----
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
apply_figure_style(sizes=(9,8,8))
# Shows: Graphical abstract: (left) mean AUROC on centered DAVIS sequences for four mask sources, prior 0.914 ties cross-attention 0.936 and beats first-frame mass 0.617/0.331; (right) margin over prior vs subject offset, only cross-attention crosses zero (6.7 px).
# Methods:
# 1. Left: centered-set mean AUROC of each mask source (8 DAVIS-2017 sequences), from the R5 position table.
# 2. Right: margin over the same backbone's centered prior versus subject offset for 16 sequences, with least-squares fits.
# 3. Crossover = zero of the fitted margin; bar = bootstrap 95% interval over sequences (20,000 resamples).
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.6,2.65),gridspec_kw=dict(width_ratios=[1,1.35]))
names=["Centered prior\n(no model)","Cross-attention\n(Wan2.1)","First-frame mass\n(CogVideoX)","First-frame mass\n(Wan2.1)"]
vals=[T[T.set=="main"][c].mean() for c in ["cog_prior","wan_R2","cog_gate","wan_R1"]]
cols=["#6B6B6B","#0072B2","#C2185B","#E69F00"]; hatch=["","","//",".."]
y=np.arange(4)[::-1]
for yi,v,c,h in zip(y,vals,cols,hatch):
    a1.barh(yi,v,color=c,hatch=h,edgecolor="white",height=0.6)
    a1.text(v+0.02,yi,f"{v:.3f}",va="center",fontsize=8)
a1.set_yticks(y); a1.set_yticklabels(names); a1.set_xlim(0,1.12); a1.set_xlabel("AUROC, centered subjects")
a1.set_title("On centered subjects, position wins")
for s,lab,c,m,ls in src[1:]:
    mg=T[s]-T[pri[s]]
    a2.scatter(T.offset,mg,marker=m,s=14,color=c,facecolors="none" if s!="wan_R2" else c,lw=0.9,zorder=3)
    b,a=np.polyfit(T.offset,mg,1); a2.plot(xs,a+b*xs,ls=ls,color=c,lw=1.2)
a2.plot([r.ci_lo,r.ci_hi],[-0.86,-0.86],color="#0072B2",lw=2)
a2.text(r.ci_hi+1,-0.86,f"crossover {r.crossover_px:.1f} px",va="center",fontsize=8,color="#0072B2")
a2.axhline(0,color="black",lw=0.7)
a2.text(44,0.05,"beats prior",ha="right",va="bottom",fontsize=8,color="#6B6B6B")
a2.set_xlim(-1,46); a2.set_ylim(-0.98,0.55)
a2.set_xlabel("Subject offset from center (px)"); a2.set_ylabel("Margin over prior")
a2.set_title("Moving the subject separates the read-outs")
fig.tight_layout(w_pad=2)
fig.savefig("draft_figs/Graphical_abstract.pdf")
check_figure(fig,"draft_figs/Graphical_abstract.pdf",final_width_in=6.6,min_pt=7)
plt.close(fig)

# ----- cell -----
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
apply_figure_style(sizes=(9,8,8))
# Shows: Graphical abstract: (left) mean AUROC on centered DAVIS sequences for four mask sources, prior 0.914 ties cross-attention 0.936 and beats first-frame mass 0.617/0.331; (right) margin over prior vs subject offset, only cross-attention crosses zero (6.7 px).
# Changed: "beats prior" note moved to the empty upper-left corner.
# Methods:
# 1. Left: centered-set mean AUROC of each mask source (8 DAVIS-2017 sequences), from the R5 position table.
# 2. Right: margin over the same backbone's centered prior versus subject offset for 16 sequences, with least-squares fits.
# 3. Crossover = zero of the fitted margin; bar = bootstrap 95% interval over sequences (20,000 resamples).
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.6,2.65),gridspec_kw=dict(width_ratios=[1,1.35]))
for yi,v,c,h in zip(y,vals,cols,hatch):
    a1.barh(yi,v,color=c,hatch=h,edgecolor="white",height=0.6)
    a1.text(v+0.02,yi,f"{v:.3f}",va="center",fontsize=8)
a1.set_yticks(y); a1.set_yticklabels(names); a1.set_xlim(0,1.12); a1.set_xlabel("AUROC, centered subjects")
a1.set_title("On centered subjects, position wins")
for s,lab,c,m,ls in src[1:]:
    mg=T[s]-T[pri[s]]
    a2.scatter(T.offset,mg,marker=m,s=14,color=c,facecolors="none" if s!="wan_R2" else c,lw=0.9,zorder=3)
    b,a=np.polyfit(T.offset,mg,1); a2.plot(xs,a+b*xs,ls=ls,color=c,lw=1.2)
a2.plot([r.ci_lo,r.ci_hi],[-0.86,-0.86],color="#0072B2",lw=2)
a2.text(r.ci_hi+1,-0.86,f"crossover {r.crossover_px:.1f} px",va="center",fontsize=8,color="#0072B2")
a2.axhline(0,color="black",lw=0.7)
a2.text(0,0.5,"above 0: beats prior",ha="left",va="top",fontsize=8,color="#6B6B6B")
a2.set_xlim(-1,46); a2.set_ylim(-0.98,0.55)
a2.set_xlabel("Subject offset from center (px)"); a2.set_ylabel("Margin over prior")
a2.set_title("Moving the subject separates the read-outs")
fig.tight_layout(w_pad=2)
fig.savefig("draft_figs/Graphical_abstract.pdf")
check_figure(fig,"draft_figs/Graphical_abstract.pdf",final_width_in=6.6,min_pt=7)
plt.close(fig)