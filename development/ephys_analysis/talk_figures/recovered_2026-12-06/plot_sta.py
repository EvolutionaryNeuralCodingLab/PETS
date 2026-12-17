import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
S=Path("/private/tmp/claude-501/s/238741220207/scratchpad"); OUT=Path("/Users/nimi/Projects/PETS/outputs/talk_2026_12_07/lfp"); OUT.mkdir(parents=True,exist_ok=True)
blocks=sys.argv[1].split(","); t=np.arange(1200)-600
def prep(x):
    x=x-x[...,300:500].mean(-1,keepdims=True)  # baseline -300..-100 ms
    return x
res={}
for b in blocks:
    z=np.load(S/f"sta/sta_{b}.npz",allow_pickle=True); d=prep(z["sacc"]); c=prep(z["ctl"])
    # drop noisy trials (per channel std > 5x median)
    sd=d.std(-1); good=sd<5*np.median(sd,axis=1,keepdims=True)
    m=np.array([d[ch][good[ch]].mean(0) for ch in range(32)]); se=np.array([d[ch][good[ch]].std(0)/np.sqrt(good[ch].sum()) for ch in range(32)])
    cm=c.mean(1); cse=c.std(1)/np.sqrt(c.shape[1])
    res[b]=(m,se,cm,cse,good.sum(1))
    fig,axs=plt.subplots(4,8,figsize=(20,10),sharex=True,sharey=True)
    for ch in range(32):
        a=axs.flat[ch]; a.fill_between(t,cm[ch]-2*cse[ch],cm[ch]+2*cse[ch],color="#bbbbbb",lw=0)
        a.fill_between(t,m[ch]-2*se[ch],m[ch]+2*se[ch],color="#E87722",alpha=.3,lw=0); a.plot(t,m[ch],color="#E87722",lw=1.2)
        a.axvline(0,color="k",lw=.6); a.set_title(f"ch{ch+1}",fontsize=8); a.tick_params(labelsize=7)
    fig.suptitle(f"PV_210 block {b}: LFP around saccade onset (right eye, n≈{int(np.median(good.sum(1)))}), mean ±2 s.e.m.; grey = random times. µV, baseline −300..−100 ms, LP 200 Hz",fontsize=11)
    fig.tight_layout(); fig.savefig(OUT/f"saccade_lfp_block_{b}.png",dpi=110); plt.close(fig)
    # summary: peak |mean| in -100..300 vs control, in units of sem
    post=(t>=-100)&(t<=300)
    zmax=np.nanmax(np.abs(m[:,post])/se[:,post],axis=1); cz=np.nanmax(np.abs(cm[:,post])/cse[:,post],axis=1)
    pk=np.argmax(np.abs(m[:,post]),axis=1); 
    print(b,"n",int(np.median(good.sum(1))),"| max|z| sacc per ch:",np.round(zmax).astype(int).tolist())
    print("   ctl max|z|:",np.round(cz).astype(int).tolist())
    print("   peak latency ms:",(t[post][pk]).tolist())
    print("   peak amp µV:",np.round(m[np.arange(32),np.where(post)[0][pk]]).astype(int).tolist())
np.save(S/f"sta_summary_{'_'.join(blocks)}.npy",res,allow_pickle=True)
