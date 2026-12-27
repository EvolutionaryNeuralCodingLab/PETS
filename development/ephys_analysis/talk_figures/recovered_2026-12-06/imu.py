import numpy as np, pandas as pd, ast
from pathlib import Path
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
rows=[]
for b in ["012","013","015","016","018","019"]:
    bp=D/f"block_{b}"
    recs=sorted((bp/"imu").glob("Recording_*.csv"))
    if not recs: print(b,"no IMU"); continue
    im=pd.read_csv(recs[0])
    acc=np.array([ast.literal_eval(v) for v in im["Acc Vec"]],float); gyr=np.array([ast.literal_eval(v) for v in im["Gyro Vec"]],float)
    t=im["Unix Time"].to_numpy(float); a=np.linalg.norm(acc,axis=1); g=np.linalg.norm(gyr,axis=1)
    dt=np.diff(t)*1000
    st=pd.read_csv(bp/"arena_videos/screen_touches.csv")
    for i,r in st.reset_index(drop=True).iterrows():
        u=pd.Timestamp(r["time"]).value/1e9
        w=(t>u-2)&(t<u+2)
        if w.sum()<10: rows.append(dict(block=b,strike=i+1,note="no IMU here")); continue
        k=np.argmax(g[w]); ka=np.argmax(np.abs(a[w]-9.81))
        rows.append(dict(block=b,strike=i+1,gyro_peak_lag_ms=round((t[w][k]-u)*1000),acc_peak_lag_ms=round((t[w][ka]-u)*1000),gyro_peak=round(g[w][k]),gyro_base=round(np.median(g[(t>u-20)&(t<u-5)])) ))
    print(b, f"IMU rows {len(t)}, dt median {np.median(dt):.1f} ms, TTL# {im['TTL (#)'].iloc[0]}..{im['TTL (#)'].iloc[-1]}, start {pd.Timestamp(t[0],unit='s')}")
print(pd.DataFrame(rows).to_string())
