"""What '3 frames from a gap' sets aside, and how well small FAST movements are confirmed by the video."""
from slow import *
for an in('PV_288','PV_143'):
    d=get(an); m=2*mins(d); r={}
    for nm,(b,a) in {'1 frame each side':(1,1),'3 after, 1 before':(1,3),'3 each side':(3,3),'100 ms after, 1 before':(1,7)}.items():
        c=t=0
        for e in'LR':
            p=detect(d[e],**OFF|dict(join=-1))[0]; na=np.isnan(d[e].k_phi.to_numpy()); t+=len(p); c+=sum(na[max(0,z.a-1-a):z.a].any() or na[z.a:z.b+1+b].any() for z in p.itertuples())
        r[nm]=round(c/m,1)
    print(an,'fast movements/min',round(t/m,1),'set aside',r)
    for e in'LR':
        if an=='PV_143' and e=='R': continue
        x=d[e]; I=pd.read_pickle(OLD/f'out/ind_{an}_{e}.pkl'); f=x.eye_frame.to_numpy(float); fi=np.clip(np.where(np.isfinite(f),f,0).astype(int),0,len(I)-1); V=I[['bx','by']].to_numpy(float)[fi]; C=x[['center_x','center_y']].to_numpy(float); p=detect(x,settle=-1.,join=-1)[1]; p=p[p.why=='']; o=[]
        for lo,hi in((.5,1),(1,1.5),(1.5,2),(2,4),(4,99)):
            k=p[(p.amp>=lo)&(p.amp<hi)]; a,b=k.a.to_numpy()-1,k.b.to_numpy(); u=C[b]-C[a]; g=((V[b]-V[a])*u).sum(1)/(u**2).sum(1); g=g[np.isfinite(g)]; o.append(f'{lo}-{hi}: {len(k)/m*2:.1f}/min confirmed {((g>.5)&(g<1.5)).mean():.2f}')
        print('  ',e,'fast, by size |',' | '.join(o))
