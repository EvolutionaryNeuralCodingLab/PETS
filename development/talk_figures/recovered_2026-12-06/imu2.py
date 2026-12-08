import numpy as np, pandas as pd, ast
from pathlib import Path
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
rows=[]; traces={}
for b in ["012","013","015","016","018","019"]:
    bp=D/f"block_{b}"
    fts=pd.read_csv(sorted((bp/"arena_videos/videos/frames_timestamps").glob("top_*.csv"))[0],index_col=0).iloc[:,0].to_numpy(float)
    im=pd.read_csv(sorted((bp/"imu").glob("Recording_*.csv"))[0])
    gyr=np.array([ast.literal_eval(v) for v in im["Gyro Vec"]],float); g=np.linalg.norm(gyr,axis=1)
    acc=np.array([ast.literal_eval(v) for v in im["Acc Vec"]],float); a=np.abs(np.linalg.norm(acc,axis=1)-9.81)
    st=pd.read_csv(bp/"arena_videos/screen_touches.csv").reset_index(drop=True)
    for i,r in st.iterrows():
        u=pd.Timestamp(r["time"]).value/1e9; k=int(np.searchsorted(fts,u))
        if k+120>=len(g): rows.append(dict(block=b,strike=i+1,note=f"beyond IMU rows ({len(g)})")); continue
        win=g[k-120:k+121]; base=np.median(g[max(0,k-1200):k-300])
        j=np.argmax(win)-120
        traces[(b,i+1)]=g[k-600:k+601]
        rows.append(dict(block=b,strike=i+1,frame=k,gyro_peak_frame_lag=j,lag_ms=round(j*16.92),gyro_peak=round(win.max()),baseline=round(base,1),acc_peak_lag=int(np.argmax(a[k-120:k+121])-120)))
df=pd.DataFrame(rows); print(df.to_string())
np.save("/private/tmp/claude-501/s/238741220207/scratchpad/imu_traces.npy",traces,allow_pickle=True)
