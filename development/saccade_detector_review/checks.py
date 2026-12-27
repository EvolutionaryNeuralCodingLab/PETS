"""Checks that need no annotation: chance level of 'returns', the two eyes against each other, pupil found straight from the video, skin movement, and the paper's event table."""
from proposed import *
rng=np.random.default_rng(1)
def hit(a,b,w=34.):
    b=np.sort(b); i=np.searchsorted(b,a); return np.minimum(np.abs(b[np.clip(i,0,len(b)-1)]-a),np.abs(b[np.clip(i-1,0,None)]-a))<w
def bino(name,L,R,span):
    c=np.mean([np.r_[hit((L+s)%span,R),hit((R+s)%span,L)].mean() for s in rng.uniform(5e3,span-5e3,20)]); print(f'   {name:34s} n {len(L)+len(R):5d}  partner in the other eye within 34 ms {np.r_[hit(L,R),hit(R,L)].mean():.2f} (chance {c:.2f})')
for an in('PV_288','PV_143'):
    d=get(an); span=mins(d)*6e4; m=2*mins(d); print('=====',an); Q={};A={}
    for e in'LR': Q[e],A[e]=detect(d[e])
    # sole slow-step marks vs extra ones
    ex=so=0
    for e in'LR':
        x=d[e]; f=x.angular_speed_r.to_numpy(float)>.8; ev=d['ev'][(d['ev'].eye==e)&d['ev'].net_angular_disp.notna()]; r=np.cumsum(np.diff(np.r_[0,f.astype(int)])==1); g=ev.assign(run=r[ev.saccade_start_ind.to_numpy(int)],slow=[not f[a+1:b+1].any() for a,b in zip(ev.saccade_start_ind,ev.saccade_end_ind)]); n=g.groupby('run').slow.transform('size'); ex+=(g.slow&(n>1)).sum(); so+=(g.slow&(n==1)).sum()
    print(f' marks whose size is only the slow frame: extra beside another mark {ex/m:.1f}/min, the only mark of that jump {so/m:.1f}/min')
    # chance level of opposite+weaker
    p=pd.concat([detect(d[e],settle=-1.,join=-1)[1].query('why==""').assign(e=e) for e in'LR']); q=p.groupby('e').shift(1); gap=(p.a-q.b-1)*FR; ow=(adiff(p.ang,q.ang)>90)&(p.pk<q.pk); big=q.amp>=1
    for lo,hi in((-1,1),(1,50),(50,100),(100,250),(250,1000),(1000,1e5)): k=big&(gap>lo)&(gap<=hi); print(f'   gap {lo:>4}-{hi:<8} n {k.sum():4d} opposite and weaker {ow[k].mean():.2f}  weaker {(p.pk<q.pk)[k].mean():.2f}')
    on=lambda f:[(f(A[e] if False else e)) for e in'LR']
    t=lambda k:k.a.to_numpy(float)*FR
    ev=d['ev']; t0=d['L'].ms_axis.iloc[0]; bino('current detector',*[ev[ev.eye==e].saccade_on_ms.to_numpy(float)-t0 for e in'LR'],span); bino('proposed',t(Q['L']),t(Q['R']),span)
    for k in('held','returned'): 
        c=[hit(t(Q[a][Q[a].kind==k]),t(Q[b])) for a,b in(('L','R'),('R','L'))]; print(f'   proposed, {k}: partner (any kind) {np.concatenate(c).mean():.2f}')
    for w in('lost tracking','pupil size jump','one-frame spike','return'):
        c=[hit(t(A[a][A[a].why==w]),t(A[b])) for a,b in(('L','R'),('R','L'))]; print(f'   set aside as {w}: any piece in other eye {np.concatenate(c).mean():.2f}')
    # video
    for e in'LR':
        I=pd.read_pickle(OLD/f'out/ind_{an}_{e}.pkl'); x=d[e]; f=x.eye_frame.to_numpy(float); fi=np.clip(np.where(np.isfinite(f),f,0).astype(int),0,len(I)-1); C=x[['center_x','center_y']].to_numpy(float); V=I[['bx','by']].to_numpy(float)[fi]; K=I[['sx','sy']].fillna(0).cumsum().to_numpy()[fi]
        for nm,z in(('held',Q[e][Q[e].kind=='held']),('returned',Q[e][Q[e].kind=='returned']),('return phase',A[e][A[e].why=='return'])):
            a,b=z.a.to_numpy()-1,z.b.to_numpy(); u=C[b]-C[a]; m2=(u**2).sum(1); k=m2>9; ag=((V[b]-V[a])*u).sum(1)/m2; sk=((K[b]-K[a])*u).sum(1)/m2; print(f'   {e} {nm:13s} n>3px {k.sum():4d}: pupil in video agrees (0.5-1.5) {((ag>.5)&(ag<1.5))[k].mean():.2f}, skin moves along by over half {(sk>.5)[k].mean():.2f}')
    for nm,z in(('current',ev[ev.net_angular_disp.notna()].rename(columns=dict(net_angular_disp='amp',peak_velocity='pk'))),('proposed',pd.concat(Q.values()))): print('   main sequence, rank corr size-peak speed',nm,round(z.amp.corr(z.pk,method='spearman'),3))
x=pd.read_pickle('../../src/eye_tracking_system_tools/figures/reproduction/main_figures/Fig_2_j/saccade_angles_data.pkl'); P=pd.concat([x['synced_df'],x['non_synced_df']]); c='peak_velocity' if 'peak_velocity' in P else None; print('paper table columns',[k for k in P.columns if 'vel' in k or 'ang' in k or 'speed' in k],len(P))
P['pk']=P[c].astype(float) if c else P.speed_profile_angular.map(np.nanmax); P['on']=P.saccade_on_ms.astype(float); P['off']=P.saccade_off_ms.astype(float); P['an']=P.overall_angle_deg.astype(float)
for S,ret in((50,True),(100,True),(100,False),(150,False)):
    n=0
    for _,k in P.groupby(['animal','block','eye']):
        k=k.sort_values('on'); on,off,pk,a=[k[z].to_numpy() for z in('on','off','pk','an')]; dead=np.zeros(len(k),bool); own=np.zeros(len(k),bool)
        for i in np.argsort(-pk):
            if dead[i]: continue
            own[i]=True
            for s in(1,-1):
                j=i+s
                while 0<=j<len(k) and (on[j]-off[i] if s==1 else on[i]-off[j])<=(S if s==1 else 17):
                    opp=adiff(a[j],a[i])>90
                    if not own[j] and pk[j]<=pk[i] and (opp and s==1 or not opp and (abs(on[j]-off[i])<=17 or not ret) or (not ret and s==1)): dead[j]=True
                    j+=s
        n+=(~dead).sum()
    print(f'paper: {len(P)} events -> {n} with settling {S} ms, returns only={ret} (x{len(P)/n:.2f})')
