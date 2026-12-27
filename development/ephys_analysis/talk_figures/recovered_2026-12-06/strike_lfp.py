import sys, numpy as np, pandas as pd
sys.path.insert(0,"/private/tmp/claude-501/s/238741220207/scratchpad"); sys.path.insert(0,"/Users/nimi/Projects/PETS/development/ephys_analysis/talk_figures")
import lfp_io as L
from event_clips import load_block_events
H=20000.0; allw=[]; meta=[]
for b in ["012","013","015","016","018","019"]:
    ev=load_block_events(L.D/f"block_{b}"); st=ev[ev.kind.str.startswith("strike")]
    d=L.windows(b,range(1,33),st.ms.to_numpy(float)-H,2*H)
    allw.append(d); meta+= [(b,int(r.strike),float(r.ms)) for _,r in st.iterrows()]
    print(b,len(st),flush=True)
np.savez_compressed("/private/tmp/claude-501/s/238741220207/scratchpad/strike_lfp.npz",w=np.concatenate(allw,axis=1).astype(np.float32),meta=np.array(meta,dtype=object))
print("done")
