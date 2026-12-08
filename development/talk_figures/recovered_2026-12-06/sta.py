import sys, time, numpy as np, pandas as pd
sys.path.insert(0,"/private/tmp/claude-501/s/238741220207/scratchpad")
import lfp_io as L
from pathlib import Path
blocks=sys.argv[1].split(","); H=600.0; rng=np.random.default_rng(0)
OUT=Path("/private/tmp/claude-501/s/238741220207/scratchpad/sta"); OUT.mkdir(exist_ok=True)
for b in blocks:
    t0=time.time()
    s=pd.read_csv(L.D/f"block_{b}"/"analysis/saccades/saccade_synced.csv")
    s=s[(s.eye=="R")&(~s.bad_detections.astype(bool))]
    on=s.saccade_on_ms.to_numpy(float)
    fs=pd.read_csv(L.D/f"block_{b}"/"analysis/final_sync_df.csv",usecols=["ms_axis"]).ms_axis
    lo,hi=fs.min()+5000,fs.max()-5000
    on=on[(on>lo)&(on<hi)]
    ctl=rng.uniform(lo,hi,len(on))
    d=L.windows(b,range(1,33),on-H,2*H); c=L.windows(b,range(1,33),ctl-H,2*H)
    np.savez_compressed(OUT/f"sta_{b}.npz",sacc=d.astype(np.float32),ctl=c.astype(np.float32),on=on,
        mag=s.set_index("saccade_on_ms").reindex(on).magnitude_raw_angular.to_numpy(),
        dphi=s.set_index("saccade_on_ms").reindex(on).delta_phi.to_numpy())
    print(b,len(on),"saccades",round(time.time()-t0),"s",flush=True)
