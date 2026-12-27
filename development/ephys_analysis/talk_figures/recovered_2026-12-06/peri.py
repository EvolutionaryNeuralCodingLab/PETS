import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/nimi/Projects/PETS/development/ephys_analysis/talk_figures")
from event_clips import load_block_events
from pathlib import Path
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03"); OUT=Path("/Users/nimi/Projects/PETS/outputs/talk_2026_12_07/figures"); OUT.mkdir(parents=True,exist_ok=True)
bins=np.arange(-5000,5001,250); onset=[]; strike=[]; picks=[]
for b in ["013","015","016","017","018","019"]:
    bp=D/f"block_{b}"; s=pd.read_csv(bp/"analysis/saccades/saccade_synced.csv"); s=s[(s.eye=="R")&(~s.bad_detections.astype(bool))]
    t=s.saccade_on_ms.values; ev=load_block_events(bp)
    for _,e in ev[ev.kind=="trial_start"].iterrows():
        if np.isfinite(e.ms):
            d=t-e.ms; onset.append(np.histogram(d,bins)[0])
            first=d[(d>0)&(d<1500)]
            picks.append(dict(block=b,trial=e.trial,ms=e.ms,first_sacc_ms=first.min() if len(first) else np.nan, n_pre=((d>-1500)&(d<0)).sum(), n_post=((d>0)&(d<1500)).sum()))
    for _,e in ev[ev.kind.str.startswith("strike")].iterrows():
        if np.isfinite(e.ms): strike.append(np.histogram(t-e.ms,bins)[0])
w=0.25; c=(bins[:-1]+bins[1:])/2000
fig,ax=plt.subplots(1,2,figsize=(10,3.4),sharey=True)
for a,arr,name,col in ((ax[0],onset,"bugs appear","#555555"),(ax[1],strike,"strike (all hits, dark worm)","#1a9e3a")):
    A=np.array(arr)/w; m=A.mean(0); se=A.std(0)/np.sqrt(len(A))
    a.fill_between(c,m-se,m+se,color="#E87722",alpha=.25,lw=0); a.plot(c,m,color="#E87722",lw=2)
    a.axvline(0,color=col,lw=2); a.set_title(f"{name}  (n={len(A)})",fontsize=11); a.set_xlabel("time from event [s]")
    for sp in ("top","right"): a.spines[sp].set_visible(False)
ax[0].set_ylabel("saccades / s (right eye)")
fig.suptitle("PV_210, day 3 (blocks 013, 015–019) · preliminary",fontsize=10,x=0.01,ha="left")
fig.tight_layout(); fig.savefig(OUT/"peri_event_saccade_rate_d3.png",dpi=200); fig.savefig(OUT/"peri_event_saccade_rate_d3.pdf")
P=pd.DataFrame(picks)
print("trials:",len(P),"| with saccade within 1.5s after onset:",P.first_sacc_ms.notna().mean().round(2),"| median latency ms:",P.first_sacc_ms.median())
print("strongest onset responses (quiet before, saccades after):")
print(P[(P.n_pre==0)].sort_values(["n_post","first_sacc_ms"],ascending=[False,True]).head(6).to_string())
print("quiet through onset (no saccade 1.5s either side):", ((P.n_pre==0)&(P.n_post==0)).sum())
print(P[(P.n_pre==0)&(P.n_post==0)].head(4).to_string())
