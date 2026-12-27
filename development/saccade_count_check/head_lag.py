exec(open('head_model.py').read().split("for eye,df in")[0])
hsp=np.linalg.norm(g,axis=1); print('gyro pct',np.percentile(hsp,[50,87,95,99]).round(1))
for eye,df in(('L',d.left),('R',d.right)):
    t=df.ms_axis.to_numpy(float); sp=np.minimum(np.hypot(df.k_phi.diff(),df.k_theta.diff()).to_numpy()*60,600); ok=np.isfinite(sp)
    I=pd.read_pickle(f'out/ind_PV_288_{eye}.pkl'); f=df.eye_frame; cam=pd.Series(np.minimum(np.hypot(I.sx,I.sy),8),I.f).reindex(f.fillna(-1).astype(int)).to_numpy()
    L=np.arange(-400,401,20)
    c=[np.corrcoef(np.log1p(sp[ok]),np.log1p(np.interp(t[ok]-l,th,hsp)))[0,1] for l in L]; o2=np.isfinite(cam); c2=[np.corrcoef(cam[o2],np.log1p(np.interp(t[o2]-l,th,hsp)))[0,1] for l in L]
    print(eye,'eye speed vs head speed: best r',round(max(c),2),'eye after head by',L[np.argmax(c)],'ms | camera wobble vs head best r',round(max(c2),2),'at',L[np.argmax(c2)],'| at 0:',round(c[20],2),round(c2[20],2))
    on=d.all_saccades[d.all_saccades.eye==eye].saccade_on_ms.to_numpy()
    mx=np.array([hsp[(th>=o-250)&(th<=o+250)].max(initial=0) for o in on]); rnd=np.random.default_rng(0).uniform(t[0]+500,t[-1]-500,2000); mr=np.array([hsp[(th>=o-250)&(th<=o+250)].max(initial=0) for o in rnd]); print('   head >30 deg/s within 250 ms: events',(mx>30).mean().round(3),'random times',(mr>30).mean().round(3))
