"""How slow a movement can we still tell from noise? Quiet stretches only (over 250 ms from any fast frame or gap): real order against the same steps in shuffled order."""
from slow import *
for an in('PV_288','PV_143'):
    d=get(an); print('==',an)
    for W in(3,5,9,15):
        A={};B={};T=0
        for e in'LR':
            P,S,v=steps(d[e]); bad=~np.isfinite(v)|(v>.8); q=~(np.convolve(bad,np.ones(31),'same')>0); T+=q.sum()*FR/6e4; R=[(a,b) for a,b in runs(q) if b-a>=60]
            for D,sh in((A,0),(B,1)):
                for a,b in R:
                    z=S[a:b+1]; 
                    if sh: z=z[rng.permutation(len(z))]
                    c=np.vstack([[0,0],np.cumsum(z,0)]); n=np.hypot(*(c[W:]-c[:-W]).T)[::W]
                    for t in(.3,.5,.75,1,1.5): D[t]=D.get(t,0)+(n>t).sum()
        print(f' window {W*FR:.0f} ms, quiet minutes {T:.1f}: moves per min over size, real vs shuffled:',' '.join(f'{t}deg {A[t]/T:.1f}/{B[t]/T:.1f}' for t in A))
