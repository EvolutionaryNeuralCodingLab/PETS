"""Prototype detector. Each rule can be switched off, so its effect can be measured alone. Not used by PETS.
Order: speed (deg per VIDEO frame) -> fast stretches cut at turns -> size from the frame BEFORE the jump -> tracking checks ->
one saccade per speed peak (weaker pieces inside the settling time belong to the stronger one) -> held / returned label."""
from pieces import *
DEF=dict(thr=.8,turn=90,min_amp=.5,skip=True,gap=1,back=100.,dia=.08,spike=True,join=1,settle=100.,ret_only=False,keep=.5)
FR=16.65
def detect(x,**kw):
    o={**DEF,**kw}; P=x[['k_phi','k_theta']].to_numpy(float); S=np.vstack([[np.nan]*2,np.diff(P,axis=0)]); v=np.hypot(*S.T)
    if o['skip'] and 'eye_frame' in x:
        f=np.diff(x.eye_frame.to_numpy(float),prepend=np.nan); v=v/np.where(f>1,f,1)
    th=np.degrees(np.arctan2(S[:,1],S[:,0])); n=len(v); nan=np.isnan(P).any(1); D=x.pupil_diameter.to_numpy(float) if 'pupil_diameter' in x else np.ones(n)
    out=[]
    for r,(a,b) in enumerate(runs(v>o['thr'])):
        s=a
        for i in range(a,b+1):
            if i==b or adiff(th[i+1],th[i])>o['turn']:
                d=P[i]-P[s-1]; out.append((r,s,i,*d,np.hypot(*d),np.nanmax(v[s:i+1]))); s=i+1
    p=pd.DataFrame(out,columns='run a b dx dy amp pk'.split()); why=np.full(len(p),'',object); med=np.nanmedian(D)
    a,b,amp,pk=p.a.to_numpy(),p.b.to_numpy(),p.amp.to_numpy(),p.pk.to_numpy(); p['ang']=np.degrees(np.arctan2(p.dy,p.dx)); ang=p.ang.to_numpy()
    why[amp<o['min_amp']]='small'
    for i in range(len(p)):
        if why[i]: continue
        if o['gap'] is not None and nan[max(0,a[i]-1-o['gap']):b[i]+1+o['gap']].any(): why[i]='lost tracking'
        elif o['back'] and nan[max(0,a[i]-1-int(round(o['back']/FR))):a[i]].any(): why[i]='just after lost tracking'
        elif o['dia'] and np.nanmax(np.abs(np.diff(D[a[i]-1:b[i]+1])),initial=0)/med>o['dia']: why[i]='pupil size jump'
        elif o['spike'] and a[i]==b[i] and b[i]+1<n and np.hypot(*(P[b[i]+1]-P[a[i]-1]))<.5*amp[i]: why[i]='one-frame spike'
    g=o['settle']/FR
    par=np.full(len(p),-1)
    if g>0 or o['join']:
        for i in np.argsort(-pk,kind='stable'):          # strongest first
            if why[i]: continue
            for step in(1,-1):
                j=i+step
                while 0<=j<len(p):
                    gap=(a[j]-b[i]-1) if step==1 else (a[i]-b[j]-1); lim=g if step==1 else o['join']  # backwards: only the start of the same movement
                    if gap>lim: break
                    if not why[j] and par[j]<0 and pk[j]<=pk[i]:
                        opp=adiff(ang[j],ang[i])>90
                        if gap<=o['join'] and not opp or (gap<=g and (opp or not o['ret_only'])): why[j]='return' if opp else 'same movement'; par[j]=i
                    j+=step
    for i in np.where(why=='')[0]:                        # if the way out is weaker than the way back, the event is still the way out
        c=[j for j in np.where(par==i)[0] if j<i and pk[j]>=.5*pk[i] and adiff(ang[j],ang[i])>90]
        if c: j=c[0]; why[j]='';par[j]=-1; why[i]='return'; par[par==i]=j; par[i]=j
    p['why'],p['parent']=why,par
    q=p[p.why==''].copy(); kept=[]; aa=q.a.to_numpy(); 
    for k,(i,r) in enumerate(q.iterrows()):               # where is the eye 150-300 ms later, or just before the next saccade
        e=int(r.b); stop=aa[k+1]-1 if k+1<len(aa) else n; w=slice(min(e+9,max(e+1,stop-3)),min(e+19,stop)); z=P[w]
        o0=np.nanmedian(P[max(0,int(r.a)-4):int(r.a)],0); u=np.array([r.dx,r.dy])/r.amp
        kept.append(float((np.nanmedian(z,0)-o0)@u/r.amp) if len(z)>=3 and stop-e>=9 and np.isfinite(z).all(1).any() else np.nan)
    q['kept']=kept; q['kind']=np.where(q.kept.isna(),'unknown',np.where(q.kept>=o['keep'],'held','returned')); return q,p
def mins(d): return (d['L'].ms_axis.iloc[-1]-d['L'].ms_axis.iloc[0])/6e4
OFF=dict(skip=False,gap=None,back=0.,dia=None,spike=False,join=0,settle=-1.)
