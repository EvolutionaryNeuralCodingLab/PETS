import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
S=Path("/private/tmp/claude-501/s/238741220207/scratchpad"); OUT=Path("/Users/nimi/Projects/PETS/outputs/talk_2026_12_07/lfp")
B=["013","015","016","017","018","019"]; t=np.arange(1200)-600
res=np.load(S/"sta_summary_013_015_016_017_018_019.npy",allow_pickle=True).item()
cols=dict(zip(B,["#1b9e77","#d95f02","#7570b3","#e7298a","#66a61e","#e6ab02"]))
chs=[1,8,10,17,23,27]
fig,axs=plt.subplots(1,len(chs),figsize=(20,4),sharey=True)
for a,ch in zip(axs,chs):
    allm=[]
    for b in B:
        m,se,cm,cse,n=res[b]; a.plot(t,m[ch-1],color=cols[b],lw=.9,label=b); allm.append(m[ch-1])
    a.plot(t,np.mean(allm,0),color="k",lw=2.2,label="mean of blocks"); a.axvline(0,color="k",lw=.6); a.axhline(0,color="#999",lw=.5)
    a.set_title(f"ch{ch}"); a.set_xlabel("ms from saccade onset"); a.set_xlim(-400,600)
    for sp in ("top","right"): a.spines[sp].set_visible(False)
axs[0].set_ylabel("µV"); axs[-1].legend(fontsize=8,frameon=False)
fig.suptitle("PV_210 day 3: saccade-triggered LFP per block (right-eye onsets, baseline −300..−100 ms, LP 200 Hz)",x=.01,ha="left")
fig.tight_layout(); fig.savefig(OUT/"saccade_lfp_per_block_overlay.png",dpi=130)
# consistency: pairwise corr of block means 0..500 ms for each channel
post=(t>=0)&(t<=500)
for ch in range(1,33):
    M=np.array([res[b][0][ch-1][post] for b in B]); C=np.corrcoef(M); iu=np.triu_indices(6,1)
    if ch in (1,7,8,10,13,17,18,23,27,30): print(f"ch{ch}: median pairwise r(0..500ms) {np.median(C[iu]):.2f}  min {C[iu].min():.2f}")
# pooled grand mean (weighted by n) all channels heat
G=np.array([sum(res[b][0][c]*res[b][4][c] for b in B)/sum(res[b][4][c] for b in B) for c in range(32)])
fig,ax=plt.subplots(figsize=(9,6)); v=np.percentile(np.abs(G[:,(t>-300)&(t<600)]),99)
im=ax.imshow(G[:,(t>=-300)&(t<600)],aspect="auto",extent=[-300,600,32.5,.5],cmap="RdBu_r",vmin=-v,vmax=v); ax.axvline(0,color="k")
ax.set_xlabel("ms from saccade onset"); ax.set_ylabel("channel"); plt.colorbar(im,label="µV"); ax.set_title("Pooled over 6 blocks (n≈2,530 saccades)",loc="left")
fig.tight_layout(); fig.savefig(OUT/"saccade_lfp_pooled_heatmap.png",dpi=130)
