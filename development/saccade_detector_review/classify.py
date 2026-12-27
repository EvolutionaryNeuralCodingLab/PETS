"""Trial sorting of every fast movement (no merging, no time rule) and of the current marks. Also exports real examples for the triage page."""
from drift_back import *; from slow import steps,ang; import json
src=open('head_link.py').read(); exec(src[src.index('b=Block'):src.index('for e in')])
out={}
CLS=['artifact','with the head','against the head','head still','unclear','no head data']
def art(p): return p.why.isin(['lost tracking','just after lost tracking','pupil size jump','one-frame spike'])
maps={}
for e in'LR':
    j,P=jumps(d[e]); j=j[(j.back>=1)&(j.back>=.25*j.amp)]; t=d[e].ms_axis.to_numpy(float); X=at(t[j.e],0)-at(t[j.pk],0); maps[e]=np.linalg.lstsq(X,P[j.e]-P[j.pk],rcond=None)[0]
def cls(e,i0,i1):
    t=d[e].ms_axis.to_numpy(float); P=d[e][['k_phi','k_theta']].to_numpy(float); X=(at(t[i1])-at(t[i0])); Y=P[i1]-P[i0]; h=np.linalg.norm(X,axis=1); Q=X@maps[e]; c=(Q*Y).sum(1)/np.hypot(*Q.T)/np.hypot(*Y.T); return np.where(h<1,'head still',np.where(c>.5,'against the head',np.where(c<-.5,'with the head','unclear'))),h
for an in('PV_288','PV_143'):
    D=get(an); m=2*mins(D); F=[];M=[]
    for e in'LR':
        p=detect(D[e],settle=-1.,join=-1)[1]; p=p[(p.why!='small')&(p.amp>=.5)].copy(); p['eye']=e; p['cls']='no head data'
        if an=='PV_288': p['cls'],p['h']=cls(e,p.a.to_numpy()-1,p.b.to_numpy())
        p.loc[art(p),'cls']='artifact'; prev=p.shift(1); p['ret']=((p.a-prev.b-1)*FR<=100)&(adiff(p.ang,prev.ang)>90)&(p.pk<prev.pk); F.append(p)
        ev=D['ev'][D['ev'].eye==e]; A=np.zeros(len(D[e]),object); A[:]=''
        for r in p.itertuples(): A[r.a:r.b+1]=r.cls
        for a,b in zip(ev.saccade_start_ind.to_numpy(int),ev.saccade_end_ind.to_numpy(int)): z=[q for q in A[a:b+1] if q]; z2=[q for q in A[a+1:b+1] if q] or z; M.append(max(set(z2),key=z2.count) if z2 else 'none')
    F=pd.concat(F); print('==',an,'fast movements/min',round(len(F)/m,1),(F.cls.value_counts()/m).round(1).to_dict()); print('  current marks/min by kind',(pd.Series(M).value_counts()/m).round(1).to_dict(),'| artifact reasons/min',(F[art(F)].why.value_counts()/m).round(1).to_dict())
    k=F[F.cls!='artifact']; print('  back within 100 ms and slower:',(k[k.ret].cls.value_counts(normalize=True)).round(2).to_dict(),'| all others:',(k[~k.ret].cls.value_counts(normalize=True)).round(2).to_dict()); print('  size/top speed median',k.groupby('cls')[['amp','pk']].median().round(1).to_dict('index'))
    for e in'LR':
        P,S,v=steps(D[e]); q=~(np.convolve(~np.isfinite(v)|(v>.8),np.ones(31),'same')>0); q2=q[1:]&q[:-1]; c=-np.mean([np.nanmean(S[1:][q2][:,i]*S[:-1][q2][:,i]) for i in(0,1)]); print('  ',e,'tracking jitter sd per axis deg',round(np.sqrt(max(c,0)),3))
def ex(an,e,t0,w,head=False):
    x=get(an)[e]; a,b=int(t0*1e3/FR),int((t0+w)*1e3/FR); P=x[['k_phi','k_theta']].to_numpy(float); f=lambda z:[None if not np.isfinite(q) else round(float(q),3) for q in z]; o=np.nanmedian(P[a:a+5],0); o=np.where(np.isfinite(o),o,0)
    ev=get(an)['ev']; ev=ev[ev.eye==e]; r=dict(an=an,eye=e,t0=t0,ms=[round(i*FR,1) for i in range(b-a)],phi=f(P[a:b,0]-o[0]),theta=f(P[a:b,1]-o[1]),v=f(np.hypot(*(P[a:b]-P[a-1:b-1]).T)),marks=[[int(q.saccade_start_ind)-a,int(q.saccade_end_ind)-a,None if np.isnan(q.net_angular_disp) else round(float(q.net_angular_disp),2)] for q in ev.itertuples() if q.saccade_end_ind>=a and q.saccade_start_ind<b])
    if head:
        t=x.ms_axis.to_numpy(float)[a:b]; H0=at(t)-at(t[:1]); r['headturn']=f(np.linalg.norm(H0,axis=1)); r['pred']=[f(z) for z in (H0@maps[e]).T]
    return r
J=pd.read_pickle('out/back_PV_288.pkl'); c=J[(J.amp.between(8,22))&(J.back>.5*J.amp)&(J.eye=='R')]; print(len(c)); 
E={'missed':ex('PV_143','R',317.70,.2),'size':ex('PV_143','L',391.40,.2),'lost':ex('PV_288','L',200.95,.4),'heads':[ex('PV_288','R',max(0,(r.a*FR-200)/1e3),.75,True) for r in c.iloc[[2,7,12,20,30,40]].itertuples()]}
json.dump(E,open('out/examples.json','w')); 
for n in('missed','size'): z=E[n]; print(n,'v',z['v'],'phi',z['phi'],'theta',z['theta'],'marks',z['marks'])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,6,figsize=(22,6))
for i,z in enumerate(E['heads']):
    ax[0,i].plot(z['ms'],z['phi'],'k.-'); ax[0,i].plot(z['ms'],z['theta'],'C1.-'); ax[1,i].plot(z['ms'],z['headturn']); ax[1,i].plot(z['ms'],z['pred'][0],'k--'); ax[1,i].plot(z['ms'],z['pred'][1],'C1--'); ax[0,i].set_title(str(z['t0']))
plt.savefig('out/heads.png',dpi=50)
