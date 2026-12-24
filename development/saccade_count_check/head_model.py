from video import *; import io,contextlib
from eye_tracking_system_tools.ephys_analysis.blocks import Block
from eye_tracking_system_tools.ephys_analysis.imu import imu_file
with contextlib.redirect_stdout(io.StringIO()): d=load('PV_288')
b=Block(H,'PV_288','2026_06_15','011'); G=pd.read_csv(imu_file(b)); g=G['Gyro Vec'].str.strip('()').str.split(',',expand=True).astype(float).to_numpy()
s=pd.read_csv(b.sync_csv,usecols=['Arena_frame','ms_axis']).dropna(); s=s[s.Arena_frame>=0].groupby('Arena_frame').ms_axis.first(); fr=np.arange(len(g)); k=np.isin(fr,s.index); th=s.loc[fr[k]].to_numpy(); g=g[k]
print('imu rows',len(g),'step ms',np.median(np.diff(th)))
for eye,df in(('L',d.left),('R',d.right)):
    t=df.ms_axis.to_numpy(float); vel=np.c_[df.k_phi.diff(),df.k_theta.diff()]*60; sp=np.hypot(*vel.T); best=None
    for lag in range(-100,101,10):
        X=np.c_[[np.interp(t-lag,th,g[:,i]) for i in range(3)]].T; hd=np.linalg.norm(X,axis=1); m=np.isfinite(vel).all(1)&(hd>20)&(sp<600)
        half=np.arange(len(t))%2000<1000; tr,te=m&half,m&~half; C=np.linalg.lstsq(X[tr],vel[tr],rcond=None)[0]; r=1-((vel[te]-X[te]@C)**2).sum()/((vel[te]-vel[te].mean(0))**2).sum()
        if best is None or r>best[0]: best=(r,lag,C,X,hd)
    r,lag,C,X,hd=best; res=np.hypot(*(vel-X@C).T); ok=np.isfinite(sp)
    runs=lambda q:int((np.diff(np.r_[0,q.astype(int)])==1).sum())
    print(eye,'held-out share of eye velocity explained by head rotation',round(r,2),'lag ms',lag,'gain norm',np.linalg.norm(C,axis=0).round(2),'| fast stretches >48deg/s before',runs(ok&(sp>48)),'after removing head-linked part',runs(ok&(res>48)),'| while head still(<20)',runs(ok&(sp>48)&(hd<20)))
