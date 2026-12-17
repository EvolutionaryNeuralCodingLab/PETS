import sys, numpy as np, pandas as pd
sys.path.insert(0, "/Users/nimi/Projects/PETS/development/ephys_analysis/talk_figures")
from event_clips import load_block_events
from pathlib import Path
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
rows=[]; cands=[]
for b in ["012","013","014","015","016","017","018","019"]:
    bp=D/f"block_{b}"
    p=bp/"analysis/saccades/saccade_synced.csv"
    if not p.exists(): print("skip",b); continue
    s=pd.read_csv(p)
    ev=load_block_events(bp)
    st=ev[ev.kind=="trial_start"].set_index("trial").ms; en=ev[ev.kind=="trial_end"].set_index("trial").ms
    on=np.zeros(len(s),bool)
    for t in st.index:
        if t in en.index: on|=(s.saccade_on_ms>=st[t])&(s.saccade_on_ms<=en[t])
    t_on=float(sum(en[t]-st[t] for t in st.index if t in en.index))/1000
    fs=pd.read_csv(bp/"analysis/final_sync_df.csv",usecols=["ms_axis"]).ms_axis
    t_tot=(fs.max()-fs.min())/1000
    # conjugate: other eye within 50 ms
    L=s[s.eye=="L"].saccade_on_ms.values; R=s[s.eye=="R"].saccade_on_ms.values
    conjL=np.array([np.min(np.abs(R-x))<50 if len(R) else False for x in L])
    rows.append(dict(block=b,min=round(t_tot/60,1),nL=len(L),nR=len(R),conj_frac=round(conjL.mean(),2) if len(L) else np.nan,
        rate_bugs_on=round(on.sum()/max(t_on,1)*60,1), rate_bugs_off=round((~on).sum()/max(t_tot-t_on,1)*60,1),
        head=s.head_movement.value_counts(dropna=False).to_dict()))
    s["block"]=b; s["bugs_on"]=on
    cands.append(s)
print(pd.DataFrame(rows).to_string())
c=pd.concat(cands)
print("\nlargest saccades:")
print(c.nlargest(10,"magnitude_raw_angular")[["block","eye","saccade_on_ms","magnitude_raw_angular","peak_velocity","head_movement","bugs_on","bad_detections"]].to_string())
print("\ncolumns:", list(c.columns))
