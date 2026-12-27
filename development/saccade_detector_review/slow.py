"""(a) Nimrod's idea: does the frame just before the first fast one already move the same way, below threshold? (b) how movements of every speed are spread, against noise.  (c) lost data."""
from proposed import *
rng=np.random.default_rng(2)
def steps(x): P=x[['k_phi','k_theta']].to_numpy(float); S=np.vstack([[np.nan]*2,np.diff(P,axis=0)]); return P,S,np.hypot(*S.T)
def ang(S): return np.degrees(np.arctan2(S[:,1],S[:,0]))
def segs(S,floor,turn=60):                             # movements of any speed: 3-frame average step above the noise floor, cut at turns
    M=pd.DataFrame(S).rolling(3,center=True,min_periods=3).mean().to_numpy(); m=np.hypot(*M.T); th=ang(M); out=[]
    for a,b in runs(m>floor):
        s=a
        for i in range(a,b+1):
            if i==b or adiff(th[i+1],th[i])>turn: D=S[s:i+1].sum(0); out.append((s,i,np.hypot(*D),np.nanmax(np.hypot(*S[s:i+1].T)))); s=i+1
    return pd.DataFrame(out,columns='a b amp pk'.split())
if __name__=='__main__':
    for an in('PV_288','PV_143'):
        d=get(an); m=2*mins(d); print('=====',an)
        for back in(1,2,3,8): 
            Z=[]
            for e in'LR':
                P,S,v=steps(d[e]); th=ang(S); sg=np.nanmedian(v[v<.5])/1.18; q=detect(d[e])[0]
                for r in q[q.amp>=1].itertuples():
                    i=r.a-back
                    if i>5 and np.isfinite(v[i]) and v[i]<=.8: Z.append((adiff(th[i],th[r.a])<45,v[i],v[i]>3*sg,(adiff(th[i],th[r.a])<45)&(v[i]>3*sg),v[i]*np.cos(np.radians(adiff(th[i],th[r.a])))/r.amp))
            Z=np.array(Z,float); print(f' {back} frame(s) before the first fast frame: n {len(Z)}, same direction {Z[:,0].mean():.2f} (chance .25), median speed {np.median(Z[:,1]):.2f}, clearly moving {Z[:,2].mean():.2f}, moving AND same way {Z[:,3].mean():.2f}, size it would add when so {np.median(Z[Z[:,3]>0,4]):.3f}')
        T=[];N=[];sm=[]
        for e in'LR':
            P,S,v=steps(d[e]); sg=np.nanmedian(v[v<.5])/1.18; fl=3*sg/np.sqrt(3); g=segs(S,fl); T.append(g[g.amp>=.5]); sm.append(fl)
            k=np.isfinite(v)&(v<.5); Sh=S.copy(); ix=np.where(k)[0]; Sh[ix]=S[rng.permutation(ix)]; Sh[~k]=np.nan; n=segs(Sh,fl); N.append(n[n.amp>=.5]) # same quiet steps, order shuffled: what noise alone makes
        T=pd.concat(T);N=pd.concat(N); print(' floor deg/frame',np.round(sm,3),'movements >=0.5 deg of any speed /min',round(len(T)/m,1),'| from shuffled quiet steps',round(len(N)/m,1),'| top speed under 0.8:',round((T.pk<=.8).sum()/m,1))
        E=[0,.2,.3,.4,.5,.65,.8,1,1.3,1.7,2.2,3,4,6,9,40]; print(' top speed bins',E); print('  real/min ',(np.histogram(T.pk,E)[0]/m).round(1)); print('  noise/min',(np.histogram(N.pk,E)[0]/m).round(1)); T.to_pickle(f'out/seg_{an}.pkl'); print('  slow ones: size, duration ms medians',T[T.pk<=.8].amp.median().round(2),((T.b-T.a+1)*FR)[T.pk<=.8].median().round(0))
        for e in'LR':
            x=d[e]; nv=x.eye_frame.isna().to_numpy(); nl=x.center_x.isna().to_numpy()&~nv; na=x.k_phi.isna().to_numpy(); t=[(b-a+1) for a,b in runs(na)]; ev=d['ev'][d['ev'].eye==e]
            f=lambda w:np.mean([na[max(0,int(a)-1-w):int(b)+1+w].any() for a,b in zip(ev.saccade_start_ind,ev.saccade_end_ind)]); xx=x.eye_frame.diff().to_numpy(); 
            print(f' {e}: rows with no video frame {nv.mean():.3f}, video but no pupil {nl.mean():.3f} | gaps {len(t)}, 1-3 frames {np.mean(np.array(t)<=3):.2f}, over 1 s {np.sum(np.array(t)>60)} | current marks touching a gap {f(0):.3f}, within 1 frame {f(1):.3f}, within 100 ms {f(6):.3f} | skipped video frame inside mark {np.mean([(xx[int(a):int(b)+1]>1).any() for a,b in zip(ev.saccade_start_ind,ev.saccade_end_ind)]):.2f}')
