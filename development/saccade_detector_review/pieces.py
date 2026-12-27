"""Pieces: fast stretches cut at turns, measured correctly (from the frame before the first fast step to the last fast frame).
Then asks the data on what time scale one piece still depends on the piece before it."""
from recheck import *
def pieces(x,thr=.8,turn=90):
    P=x[['k_phi','k_theta']].to_numpy(float); S=np.vstack([[np.nan]*2,np.diff(P,axis=0)]); v=np.hypot(*S.T); th=np.degrees(np.arctan2(S[:,1],S[:,0])); out=[]
    for r,(a,b) in enumerate(runs(v>thr)):
        s=a
        for i in range(a,b+1):
            if i==b or adiff(th[i+1],th[i])>turn:
                D=P[i]-P[s-1]; out.append((r,s,i,*D,np.hypot(*D),np.nanmax(v[s:i+1]))); s=i+1
    p=pd.DataFrame(out,columns='run a b dx dy amp pk'.split()); p['ang']=np.degrees(np.arctan2(p.dy,p.dx)); return p,P,v
if __name__=='__main__':
  fr=16.65
  for an in('PV_288','PV_143'):
    d=get(an); Q=[]
    for e in'LR':
        p,P,v=pieces(d[e]); nan=np.isnan(P).any(1); cn=np.r_[0,np.cumsum(nan)]
        q=p.shift(1); g=pd.DataFrame(dict(gap=p.a-q.b-1,rev=(adiff(p.ang,q.ang)>120),ratio=p.amp/q.amp,pk=p.pk/q.pk,big=q.amp>=2)); g['nan']=[cn[int(a)]-cn[int(b)] if np.isfinite(b) else 1 for a,b in zip(p.a,q.b)]; Q.append(g)
    g=pd.concat(Q); g=g[(g.nan==0)&g.big]; b=pd.cut(g.gap*fr,[-1,0,17,34,51,68,101,151,251,501,1001,3000,1e9])
    print(an,'pairs after a movement of 2 deg or more'); print(g.groupby(b).agg(n=('rev','size'),opposite=('rev','mean'),size_ratio=('ratio','median'),speed_ratio=('pk','median')).round(2))
  # average shape after an isolated jump
  for an in('PV_288','PV_143'):
    d=get(an)
    for e in'LR':
        p,P,v=pieces(d[e]); F=v>.8; A=[]
        for q in p[(p.amp>=3)].itertuples():
            a,b=q.a,q.b
            if a<20 or b+40>=len(v) or F[a-12:a].any() or np.isnan(P[a-12:b+37]).any() or F[b+13:b+37].sum()>1: continue
            u=np.array([q.dx,q.dy])/q.amp; o=np.median(P[a-6:a],0); A.append(((P[b:b+37]-o)@u)/((P[b]-o)@u))
        A=np.array(A); print(an,e,'isolated jumps',len(A),'position kept, fraction of jump at 0,17,33,50,83,133,200,300,500,600 ms',np.median(A[:,[0,1,2,3,5,8,12,18,30,36]],0).round(2)); f=A[:,18]; print('   kept at 300 ms: share of jumps <0.25, .25-.5, .5-.75, >.75:',np.histogram(f,[-9,.25,.5,.75,9])[0]/len(f))
