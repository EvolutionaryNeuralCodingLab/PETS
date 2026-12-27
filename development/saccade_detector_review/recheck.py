"""Re-derives the count from the traces alone, with its own copy of the rule, and sorts each current event by what its reported size measures."""
from data import *; import numpy as np, pandas as pd
def runs(m):
    d=np.diff(np.r_[0,m.astype(int),0]); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]-1))
def adiff(a,b): return abs((a-b+180)%360-180)
if __name__=='__main__':
  for an in('PV_288','PV_143'):
    d=get(an); tot={}; mins=(d['L'].ms_axis.iloc[-1]-d['L'].ms_axis.iloc[0])/6e4
    for e in'LR':
        x=d[e]; P=x[['k_phi','k_theta']].to_numpy(float); S=np.vstack([[np.nan]*2,np.diff(P,axis=0)]); v=np.hypot(*S.T); fast=v>.8; R=runs(fast)
        if R[-1][1]==len(v)-1: R=R[:-1]
        c=dict(runs=len(R),marks=0,nosize=0,only_slow_step=0,cut_at_turn=0,runs_without_mark=0,lost_1frame=0,lost_big=0,runs_gap1=0,runs_gap2_6=0)
        th=np.degrees(np.arctan2(S[:,1],S[:,0])); mine=[]
        for k,(a,b) in enumerate(R):
            q=b+1; rows=np.arange(a,q+1); an_=th[rows]; dd=np.array([adiff(an_[i+1],an_[i]) for i in range(len(rows)-1)])
            cut=[0]+np.where(dd>90)[0].tolist()+[len(rows)-1]; got=0
            for s,t in zip(cut[:-1],cut[1:]):
                if t-s+1<2: continue
                n=np.hypot(*(P[rows[t]]-P[rows[s]]))
                if n<.5: continue
                got+=1; mine.append((rows[s],rows[t],n)); c['nosize']+=np.isnan(n)
                if np.isfinite(n) and not fast[rows[s]+1:rows[t]+1].any(): c['only_slow_step']+=1
            c['marks']+=got; c['cut_at_turn']+=max(got-1,0)
            full=np.hypot(*(P[b]-P[a-1]))
            if got==0:
                c['runs_without_mark']+=1; c['lost_1frame']+=a==b; c['lost_big']+=full>=2
            if k:
                g=a-R[k-1][1]-1; c['runs_gap1']+=g==1; c['runs_gap2_6']+=2<=g<=6
        ev=d['ev'][d['ev'].eye==e]; same=sorted((int(r.saccade_start_ind),int(r.saccade_end_ind)) for r in ev.itertuples())==sorted((int(a),int(b)) for a,b,_ in mine)
        c['identical_to_detector']=same; print(an,e,c)
        for k,z in c.items(): tot[k]=tot.get(k,0)+z
    print(' per min per eye:',{k:round(z/2/mins,1) for k,z in tot.items() if k!='identical_to_detector'})
