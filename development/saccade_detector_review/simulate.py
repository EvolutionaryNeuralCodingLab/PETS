"""Known answer without annotation: add jumps of known time and size to real QUIET stretches (real tracking noise, real frame timing) and see what each detector says."""
from proposed import *; from eye_tracking_system_tools.analysis.param_tune import detect_eye
rng=np.random.default_rng(0)
def wave(t,amp,dur,keep,tau):                             # t in ms from onset: smooth jump, then drift back to `keep`
    s=np.clip(t/dur,0,1); j=s-np.sin(2*np.pi*s)/2/np.pi; r=np.where(t>dur+17,1-(1-keep)*(1-np.exp(-(t-dur-17)/tau)),1); return amp*j*r
def quiet(d,L=60):
    for e in'LR':
        x=d[e]; P=x[['k_phi','k_theta']].to_numpy(float); v=np.r_[np.nan,np.hypot(*np.diff(P,axis=0).T)]; ok=np.isfinite(v)&(v<.5); s=0
        for a,b in runs(ok):
            for i in range(a,b-L,L): yield x.iloc[i:i+L]
def run(an,keep,N=400):
    d=get(an); W=list(quiet(d)); W=[W[i] for i in rng.permutation(len(W))[:N]]; R=[]
    for x in W:
        amp=rng.uniform(1.5,15); dur=20+2.5*amp+rng.uniform(0,10); t0=(25+rng.uniform())*FR; a=rng.uniform(0,2*np.pi); y=x.reset_index(drop=True).copy(); w=wave(np.arange(len(y))*FR-t0,amp,dur,keep,70.)
        y['k_phi']+=w*np.cos(a); y['k_theta']+=w*np.sin(a)
        for c in('angular_speed_phi','angular_speed_theta','angular_speed_r'): y=y.drop(columns=c)
        c=detect_eye(y)[1]; q=detect(y)[0]; R.append((amp,len(c),len(q),c.net_angular_disp.max()/amp if len(c) else np.nan,q.amp.max()/amp if len(q) else np.nan))
    R=np.array(R); print(an,f'keep {keep}: N {len(R)} | current: marks per jump {R[:,1].mean():.2f}, missed {(R[:,1]==0).mean():.3f}, counted twice or more {(R[:,1]>1).mean():.2f}, size {np.nanmedian(R[:,3]):.2f} | proposed: {R[:,2].mean():.2f}, missed {(R[:,2]==0).mean():.3f}, twice+ {(R[:,2]>1).mean():.3f}, size {np.nanmedian(R[:,4]):.2f}')
def pairs(an,N=250):                                      # two REAL jumps close together: what does the settling rule cost?
    d=get(an); W=list(quiet(d)); 
    for isi in(50,100,150,200,300):
        R=[]
        for i in rng.permutation(len(W))[:N]:
            y=W[i].reset_index(drop=True).copy(); 
            t0=(12+rng.uniform())*FR
            for k in(0,1):
                amp=rng.uniform(2,12); dur=20+2.5*amp; a=rng.uniform(0,2*np.pi); w=wave(np.arange(len(y))*FR-t0,amp,dur,1,70.); y['k_phi']+=w*np.cos(a); y['k_theta']+=w*np.sin(a); t0+=dur+isi
            y=y.drop(columns=['angular_speed_phi','angular_speed_theta','angular_speed_r']); R.append((len(detect_eye(y)[1]),len(detect(y)[0]),len(detect(y,settle=50)[0]),len(detect(y,ret_only=True)[0])))
        print(an,'two real jumps',isi,'ms apart, mean count: current, proposed 100, 50, 100 returns only',np.mean(R,0).round(2))
if __name__=='__main__':
    for an in('PV_288','PV_143'):
        for k in(1,.75,.5,.25,0): run(an,k)
        pairs(an)
