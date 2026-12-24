import sys; from video import *; import io,contextlib
from eye_tracking_system_tools.ephys_analysis.blocks import Block
from eye_tracking_system_tools.ephys_analysis.imu import head_speed
an=sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()): d=load(an)
mins=(d.left.ms_axis.iloc[-1]-d.left.ms_axis.iloc[0])/6e4
hs=head_speed(Block(H,an,'2026_06_15','011')) if an=='PV_288' else None
allr=[]
for eye,df in(('L',d.left),('R',d.right)):
    I=pd.read_pickle(f'out/ind_{an}_{eye}.pkl'); f=df.eye_frame.to_numpy(float); fi=np.where(np.isfinite(f),f,-1).astype(int)
    cx,cy=df.center_x.to_numpy(float),df.center_y.to_numpy(float); ok=(fi>=0)&(fi<len(I)); bx=np.where(ok,I.bx.to_numpy()[np.clip(fi,0,len(I)-1)],np.nan); by=np.where(ok,I.by.to_numpy()[np.clip(fi,0,len(I)-1)],np.nan)
    SX,SY=I.sx.fillna(0).cumsum().to_numpy(),I.sy.fillna(0).cumsum().to_numpy()
    r=np.hypot(cx-bx,cy-by); print(an,eye,'DLC vs dark-pupil px: median',np.nanmedian(r).round(1),'corr x,y',np.round([pd.Series(cx).corr(pd.Series(bx)),pd.Series(cy).corr(pd.Series(by))],3))
    x=dlc(an,eye); lk=np.stack([x[(b,'likelihood')].to_numpy(float) for b in x.columns.get_level_values(0).unique() if b.startswith('Pupil')],1); npt=(lk>.95).sum(1)
    D=df.major_ax.to_numpy(); dD=np.abs(np.diff(D,prepend=np.nan))/np.nanmedian(D); v=df.angular_speed_r.to_numpy(float); above=np.isfinite(v)&(v>.8); run=np.cumsum(np.diff(np.r_[0,above.astype(int)])==1)
    e=d.all_saccades[d.all_saccades.eye==eye].sort_values('saccade_on_ms'); t=df.ms_axis.to_numpy(float); phi,th=df.k_phi.to_numpy(float),df.k_theta.to_numpy(float)
    prev=None
    for _,q in e.iterrows():
        a,b=int(q.saccade_start_ind),int(q.saccade_end_ind); a0=max(0,a-1); w=slice(max(0,a-3),b+4)
        rec=dict(eye=eye,on=q.saccade_on_ms,off=q.saccade_off_ms,run=run[a],amp=q.net_angular_disp,pv=q.peak_velocity,ang=q.overall_angle_deg,conc=q.concurrency)
        rec['bad']=bool(np.isnan(cx[w]).any() or np.nanmax(np.r_[0,dD[a0:b+2]])>.08 or (fi[w]>=0).any() and npt[np.clip(fi[w][fi[w]>=0],0,len(npt)-1)].min()<8)
        dv=np.array([cx[b]-cx[a0],cy[b]-cy[a0]]); iv=np.array([bx[b]-bx[a0],by[b]-by[a0]]); sv=np.array([SX[min(fi[b],len(SX)-1)]-SX[fi[a0]],SY[min(fi[b],len(SX)-1)]-SY[fi[a0]]]) if fi[b]>0 and fi[a0]>0 else np.array([np.nan]*2)
        m=np.hypot(*dv); rec.update(px=m,agree=float(iv@dv/m**2) if m>0 else np.nan,cam=float(sv@dv/m**2) if m>0 else np.nan,campx=np.hypot(*sv))
        rec['head']=hs[1][(hs[0]>=q.saccade_on_ms-100)&(hs[0]<=q.saccade_on_ms+100)].max(initial=0) if hs else (30*2 if q.get('head_movement')==True else 0)
        allr.append(rec)
A=pd.DataFrame(allr); A.to_pickle(f'out/ev_{an}.pkl')
g=A[(A.px>3)]; print('events >3px',len(g),'of',len(A)); 
for n,k in(('clean tracking',g[~g.bad]),('doubtful tracking',g[g.bad])): print(' ',n,len(k),'independent agreement median',k.agree.median().round(2),'confirmed (0.5-1.5)',round(k.agree.between(.5,1.5).mean(),2),'| camera shift >50% of movement',round((k.cam>.5).mean(),2),'camera px median',k.campx.median().round(2))
for eye in 'LR':
    k=A[A.eye==eye].reset_index(drop=True); n0=len(k)
    # ladder
    k=k.assign(amp0=k.amp.fillna(0)); first=k.groupby('run').amp0.idxmax(); k1=k.loc[sorted(first)].reset_index(drop=True)
    ep=(k1.on-k1.off.shift(1)>100).cumsum(); eps=k1.groupby(ep)
    tot=k.groupby((k.on-k.off.shift(1)>100).cumsum())
    ep2=pd.DataFrame(dict(n=tot.size(),bad=tot.bad.any(),amp=tot.amp.max(),pv=tot.pv.max(),dur=tot.off.max()-tot.on.min(),cam=tot.apply(lambda z:z.cam.iloc[int(np.argmax(z.amp.fillna(0).to_numpy()))]),hd=tot['head'].max()))
    print(eye,'events',n0,round(n0/mins,1),'/min -> one per fast stretch',len(k1),round(len(k1)/mins,1),'-> one per movement (gap>100ms)',len(ep2),round(len(ep2)/mins,1),'-> clean tracking',int((~ep2.bad).sum()),round((~ep2.bad).sum()/mins,1),'| marks per movement',ep2.n.value_counts().sort_index().head(8).to_dict(),'max',ep2.n.max(),'| events in episodes >1s',int(ep2[ep2.dur>1000].n.sum()),'in',int((ep2.dur>1000).sum()))
    na=int(k.amp.isna().sum()); kk=k[k.amp.notna()].reset_index(drop=True); ret=np.zeros(len(kk),bool)
    for i in range(1,len(kk)):
        for j in range(i-1,-1,-1):
            if kk.on[i]-kk.off[j]>250: break
            if abs((kk.ang[i]-kk.ang[j]+180)%360-180)>120 and not ret[j]: ret[i]=True; break
    print('   no-size (NaN) events',na,'| returning against the previous event within 250 ms',int(ret.sum()),'| net<1 deg',int((kk.amp<1).sum()),'| first step ignored in size: see below')
    print('   head: median',k['head'].median(),' events with doubtful tracking',int(k.bad.sum()))
