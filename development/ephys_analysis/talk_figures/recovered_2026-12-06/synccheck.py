import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, "/Users/nimi/Projects/PETS/development/ephys_analysis/talk_figures")
from event_clips import load_block_events
from pathlib import Path
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
for b in ["012","013","014","015","016","017","018","019"]:
    bp=D/f"block_{b}"; ts=sorted((bp/"arena_videos/videos/frames_timestamps").glob("top_*.csv"))[0]
    fts=pd.read_csv(ts,index_col=0).iloc[:,0].to_numpy(float)
    oe=list((bp/"oe_files").glob("*/parsed_events.csv"))[0]
    pe=pd.read_csv(oe); attl=pe["Arena_TTL"].dropna().to_numpy()
    fs=pd.read_csv(bp/"analysis/final_sync_df.csv",usecols=["Arena_TTL","Arena_frame","ms_axis"])
    fs=fs[fs.Arena_frame>=0]
    fr=fs.Arena_frame.to_numpy(int); ms=fs.ms_axis.to_numpy(float)
    ok=fr<len(fts); u=fts[fr[ok]]*1000; m=ms[ok]
    A=np.vstack([u-u[0],np.ones_like(u)]).T; coef,*_=np.linalg.lstsq(A,m,rcond=None); res=m-A@coef
    drift_ppm=(coef[0]-1)*1e6
    # frame interval stats
    dts=np.diff(fts)*1000
    print(f"{b}: frames_ts={len(fts)} arenaTTL={len(attl)} synced_frames={fr.max()+1} | clock slope {drift_ppm:+.0f} ppm, residual sd {res.std():.2f} ms, max {np.abs(res).max():.1f} ms | frame dt median {np.median(dts):.2f} ms, >25ms gaps {np.sum(dts>25)}")
    ev=load_block_events(bp); st=ev[ev.kind.str.startswith("strike")]
    for _,e in st.iterrows():
        un=pd.Timestamp(e.wall).value/1e9
        k=np.searchsorted(fts,un); near=min(abs(fts[min(k,len(fts)-1)]-un),abs(fts[max(k-1,0)]-un))*1000
        # predicted ms from linear fit vs table lookup
        pred=coef[0]*(un*1000-u[0])+coef[1]
        print(f"   strike {int(e.strike)} ms={e.ms:.1f}  nearest frame {near:.1f} ms away  fit-vs-lookup {e.ms-pred:+.1f} ms")
