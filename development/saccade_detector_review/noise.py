"""Nimrod's notes 4 and 9. (a) Is a slow movement real? The same movement measured by a second method (dark pupil in the video, no DLC), against the same test at shifted times.
(b) how the tracking noise varies through a block. (c) single-frame gaps: is there a saccade broken by them?"""
from slow import *
for an in('PV_288','PV_143'):
    d=get(an); m=mins(d)
    for e in'LR':
        x=d[e]; P,S,v=steps(x); n=len(v); I=pd.read_pickle(OLD/f'out/ind_{an}_{e}.pkl'); f=x.eye_frame.to_numpy(float); fi=np.clip(np.where(np.isfinite(f),f,0).astype(int),0,len(I)-1); C=x[['center_x','center_y']].to_numpy(float); V=I[['bx','by']].to_numpy(float)[fi]; V[~np.isfinite(f)]=np.nan
        q=~np.isfinite(v)|(v>.8); st=~(np.convolve(q,np.ones(31),'same')>0)
        w=pd.Series(np.where(st,v,np.nan)).rolling(600,min_periods=120).median().dropna()/1.18*4.2/np.sqrt(2)
        print('==',an,e,'step noise (99th pct-like, deg/frame) through block, pct 5,50,95,100:',np.percentile(w,[5,50,95,100]).round(2),'| still steps 99, 99.9 pct',np.nanpercentile(v[st],[99,99.9]).round(2),'px per deg',round(np.nanmedian(np.hypot(*np.diff(C,axis=0).T)[v[1:]>2]/v[1:][v[1:]>2]),2))
        g=segs(S,3*np.nanmedian(v[v<.5])/1.18/np.sqrt(3)); g=g[(g.pk<=.8)&(g.a>5)&(g.b<n-5)]
        def sm(Z,i): return np.nanmean(np.stack([Z[np.clip(i+k,0,n-1)] for k in(-2,-1,0)]),0)
        def sa(Z,i): return np.nanmean(np.stack([Z[np.clip(i+k,0,n-1)] for k in(0,1,2)]),0)
        out=[]
        for lo,hi in((.3,.5),(.5,.75),(.75,1),(1,2),(2,9)):
            k=g[(g.amp>=lo)&(g.amp<hi)]; a,b=k.a.to_numpy()-1,k.b.to_numpy(); u=sa(C,b)-sm(C,a); w2=sa(V,b)-sm(V,a); ag=(u*w2).sum(1)/(u**2).sum(1)
            s=3000; ch=sa(V,(b+s)%n)-sm(V,(a+s)%n); ac=(u*ch).sum(1)/(u**2).sum(1); h=np.hypot(*(sa(P,b)-sm(P,a)).T); y=lambda z:np.nanmean(((z>.5)&(z<1.5))[np.isfinite(z)]) if np.isfinite(z).any() else np.nan
            out.append(f'{lo}-{hi}: {len(k)/m:.1f}/min confirmed {y(ag):.2f} (chance {y(ac):.2f}) lasts {np.nanmean(h>=.6*lo):.2f}')
        print('   slow movements by size |',' | '.join(out))
        na=np.isnan(P).any(1); R=[r for r in runs(na) if r[0]>4 and r[1]<n-5]; one=[a for a,b in R if a==b]; z=[]
        for L in(1,2,3): 
            k=[(a,b) for a,b in R if b-a+1==L]; c=0;t=0;turn=0
            for a,b in k:
                D=P[b+1]-P[a-1]; sp=np.hypot(*D)/(L+1); pre,po=P[a-1]-P[a-2],P[b+2]-P[b+1]
                if not np.isfinite(sp+pre.sum()+po.sum()): continue
                t+=1; fast=sp>.8 ; nb=[q for q in(pre,po) if np.hypot(*q)>.3]; ok=fast and len(nb)>0 and all(adiff(np.degrees(np.arctan2(q[1],q[0])),np.degrees(np.arctan2(D[1],D[0])))<60 for q in nb); c+=ok; turn+=fast and not ok
            z.append(f'{L} frame: {len(k)} gaps, usable {t}, fast and same direction {c}, fast but not matching {turn}')
        nv=x.eye_frame.isna().to_numpy(); print('   gaps |',' | '.join(z),'| 1-frame gaps that are missing video',sum(nv[a] for a in one),'of',len(one))
