import numpy as np, pandas as pd
from pathlib import Path
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
for b in ["018","019"]:
    bp=D/f"block_{b}"; ts=sorted((bp/"arena_videos/videos/frames_timestamps").glob("top_*.csv"))[0]
    fts=pd.read_csv(ts,index_col=0).iloc[:,0].to_numpy(float)
    fs=pd.read_csv(bp/"analysis/final_sync_df.csv",usecols=["Arena_frame","ms_axis"]); fs=fs[fs.Arena_frame>=0]
    fr=fs.Arena_frame.to_numpy(int); ms=fs.ms_axis.to_numpy(float); ok=fr<len(fts)
    u=fts[fr[ok]]*1000; m=ms[ok]; fr=fr[ok]
    c=np.polyfit(u-u[0],m,1); r=m-np.polyval(c,u-u[0])
    bad=np.where(np.abs(r)>50)[0]
    print(b,"bad rows",len(bad),"frames",fr[bad].min() if len(bad) else None,"-",fr[bad].max() if len(bad) else None,"ms",m[bad].min() if len(bad) else None,"-",m[bad].max() if len(bad) else None)
    print("   residual at bad:",np.unique(np.round(r[bad])) [:5])
    # unix jumps around
    d=np.diff(fts)*1000; j=np.where(np.abs(d-16.92)>20)[0]; print("   ts jumps (frame, dt ms):",[(int(i),round(d[i],1)) for i in j[:6]])
    # other cameras same?
    for cam in ["front","left","right"]:
        t2=pd.read_csv(sorted((bp/"arena_videos/videos/frames_timestamps").glob(f"{cam}_*.csv"))[0],index_col=0).iloc[:,0].to_numpy(float)
        d2=np.diff(t2)*1000; j2=np.where(np.abs(d2-16.92)>20)[0]; print(f"   {cam}: n={len(t2)} jumps {[(int(i),round(d2[i],1)) for i in j2[:4]]}")
