"""PV_288: is the eye turning AGAINST the head (compensation), or WITH it (a gaze shift)? The gyro and camera axes are not calibrated to each other, so the
sign comes from slow eye movement while the head turns, which is compensation by its nature: map learned there, then applied to jumps and drift backs."""
from drift_back import *
b=Block(H,'PV_288','2026_06_15','011'); G=pd.read_csv(imu_file(b)); g=G['Gyro Vec'].str.strip('()').str.split(',',expand=True).astype(float).to_numpy()
s=pd.read_csv(b.sync_csv,usecols=['Arena_frame','ms_axis']).dropna(); s=s[s.Arena_frame>=0].groupby('Arena_frame').ms_axis.first(); fr=np.arange(len(g)); k=np.isin(fr,s.index); th=s.loc[fr[k]].to_numpy(); g=g[k]; g=g-np.median(g[np.linalg.norm(g,axis=1)<5],0)
Th=np.vstack([[0]*3,np.cumsum((g[1:]+g[:-1])/2*np.diff(th)[:,None]/1e3,0)]); rng=np.random.default_rng(0); d=get('PV_288')
at=lambda q,lag=0:np.c_[[np.interp(np.asarray(q)-lag,th,Th[:,i]) for i in range(3)]].T
R2=lambda Y,Q:1-((Y-Q)**2).sum()/(Y**2).sum()
for e in'LR':
    x=d[e]; j,P=jumps(x); t=x.ms_axis.to_numpy(float); j=j[(j.back>=1)&(j.back>=.25*j.amp)].reset_index(drop=True); a,pk,en=j.a.to_numpy()-1,j.pk.to_numpy(),j.e.to_numpy()
    YJ,YB=P[pk]-P[a],P[en]-P[pk]; print('=====',e,'n',len(j))
    L=range(-60,61,10)
    def cv(X,Y):
        f=np.arange(len(Y))%5; Q=np.zeros_like(Y)
        for i in range(5): Q[f==i]=X[f==i]@np.linalg.lstsq(X[f!=i],Y[f!=i],rcond=None)[0]
        return R2(Y,Q)
    for n,Y,i0,i1 in(('jump',YJ,a,pk),('back',YB,pk,en)):
        r=[cv(at(t[i1],l)-at(t[i0],l),Y) for l in L]; X=at(t[i1],L[int(np.argmax(r))])-at(t[i0],L[int(np.argmax(r))]); sh=[cv(X[rng.permutation(len(X))],Y) for _ in range(50)]
        print(f' {n}: held-out share predicted, best {max(r):.2f} with eye after head by {L[int(np.argmax(r))]} ms; at 0 {r[6]:.2f}; heads shuffled between events {np.mean(sh):.2f} (max {max(sh):.2f})')
    XJ,XB=at(t[pk])-at(t[a]),at(t[en])-at(t[pk]); fit=lambda X,Y:np.linalg.lstsq(X,Y,rcond=None)[0]; CJ,CB=fit(XJ,YJ),fit(XB,YB)
    print(' map from jumps used on drift backs',round(R2(YB,XB@CJ),2),'| map from drift backs used on jumps',round(R2(YJ,XJ@CB),2),'| gains (sing. values) jump',np.linalg.svd(CJ)[1].round(2),'back',np.linalg.svd(CB)[1].round(2))
    # slow compensation map: 100 ms windows, eye never fast from 150 ms before, away from the jumps used, head turning >3 deg/s
    v=np.r_[np.nan,np.hypot(*np.diff(P,axis=0).T)]; W=6; ok=[i for i in range(60,len(P)-W,W) if np.isfinite(v[i-9:i+W+1]).all() and v[i-9:i+W+1].max()<.6]; ok=np.array(ok)
    XS=at(t[ok+W])-at(t[ok]); YS=P[ok+W]-P[ok]; h=np.linalg.norm(XS,axis=1); m=(h>.3); CS=fit(XS[m],YS[m]); print(' slow windows with head turning',m.sum(),'median head turn',np.median(h[m]).round(2),'held-out',round(cv(XS[m],YS[m]),2),'gain',np.linalg.svd(CS)[1].round(2))
    for n,X,Y in(('jump',XJ,YJ),('back',XB,YB)):
        Q=X@CS; c=(Q*Y).sum(1)/np.hypot(*Q.T)/np.hypot(*Y.T); print(f'   {n}: eye goes the compensating way (within 60 deg) {(c>.5).mean():.2f}, the opposite way {(c<-.5).mean():.2f} (chance .33 each); prediction from slow map {R2(Y,Q):.2f}; median angle {np.degrees(np.arccos(np.median(c))):.0f}')
    # frame by frame over the whole event
    u=[(P[i:k+1]-P[i],at(t[i:k+1])-at(t[i])) for i,k in zip(a,en)]; Y=np.vstack([q[0] for q in u]); X=np.vstack([q[1] for q in u]); C=fit(X,Y); f=[1-((y-z@C)**2).sum()/(y**2).sum() for y,z in u]; print(' whole path, one map: share explained',round(R2(Y,X@C),2),'median per event',np.median(f).round(2),'| events above 0.5:',np.mean(np.array(f)>.5).round(2))
    # do ALL proposed events follow, and does head return too
    hr=np.linalg.norm(XJ+XB,axis=1)/np.linalg.norm(XJ,axis=1); er=np.hypot(*(YJ+YB).T)/np.hypot(*YJ.T); print(' left over after the return, share of the jump: head',np.median(hr).round(2),'eye',np.median(er).round(2),'rank corr',pd.Series(hr).corr(pd.Series(er),method='spearman').round(2))
