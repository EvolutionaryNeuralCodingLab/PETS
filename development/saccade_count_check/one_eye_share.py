import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np
rng=np.random.default_rng(1)
def epis(k,G):
    k=k.sort_values('on').reset_index(drop=True); g=k.groupby((k.on-k.off.cummax().shift(1)>G).cumsum()); return pd.DataFrame(dict(on=g.on.min(),off=g.off.max(),n=g.size(),amp=g.amp.max()))
def near(on,off,ON,OFF,pad):   # does any [ON,OFF] overlap [on-pad,off+pad]
    o=np.argsort(ON); ON,OFF=ON[o],np.maximum.accumulate(OFF[o]); j=np.searchsorted(ON,off+pad,side='right')-1
    return (j>=0)&(OFF[np.clip(j,0,None)]>=on-pad)
def rep(A,name):
    tot=len(A); mono=A[A.conc=='monocular']; res=[]; onset=[];onsh=[];ch=[]; ep=[]; splits=0; ov=0; short=[]
    for bl,k in A.groupby('blk'):
        E={e:epis(k[k.eye==e],100) for e in'LR' if (k.eye==e).any()}
        if len(E)<2: continue
        for a,b in(('L','R'),('R','L')):
            m=k[(k.eye==a)&(k.conc=='monocular')]; z=k[k.eye==b]; ON,OFF=z.on.to_numpy(float),z.off.to_numpy(float)
            res+=list(near(m.on.to_numpy(float),m.off.to_numpy(float),ON,OFF,34)); lo,hi=k.on.min(),k.on.max()
            for _ in range(5):
                s=lo+(m.on.to_numpy(float)-lo+rng.uniform(5e3,hi-lo-5e3))%(hi-lo); ch+=list(near(s,s+(m.off-m.on).to_numpy(float),ON,OFF,34))
            q=E[a]; Z=E[b]; short+=list(((q.off-q.on)<=500).to_numpy()); so=np.sort(Z.on.to_numpy()); i=np.searchsorted(so,q.on.to_numpy()); dn=np.minimum(np.abs(so[np.clip(i,0,len(so)-1)]-q.on),np.abs(so[np.clip(i-1,0,None)]-q.on)); onset+=list((dn<34).to_numpy()); ov+=0
            ep+=list(near(q.on.to_numpy(),q.off.to_numpy(),Z.on.to_numpy(),Z.off.to_numpy(),34)); splits+=len(q)
    r=np.array(res); s=np.array(short); on=np.array(onset); e=np.array(ep)
    print(f'{name}: events {tot}, no size {A.amp.isna().mean():.3f}, movements {splits}, marks/movement {tot/splits:.2f} | monocular as detected {len(mono)/tot:.3f}; of those, other eye has an event overlapping +-34ms {r.mean():.3f} (chance {np.mean(ch):.3f}) | merged: no same-onset partner(34ms) {1-on.mean():.3f}, short ones only {1-on[s].mean():.3f}; no overlapping movement at all {1-e.mean():.3f}, short only {1-e[s].mean():.3f}')
for an in('PV_288','PV_143'):
    A=pd.read_pickle(f'out/ev_{an}.pkl'); A['blk']=an; rep(A,an); rep(A[~A.bad],an+' clean')
x=pd.read_pickle('../../src/eye_tracking_system_tools/figures/reproduction/main_figures/Fig_2_j/saccade_angles_data.pkl')
c=dict(saccade_on_ms='on',saccade_off_ms='off',net_angular_disp='amp')
P=pd.concat([x['synced_df'].assign(conc='concurrent'),x['non_synced_df'].assign(conc='monocular')]).rename(columns=c); P['blk']=P.animal.astype(str)+'_'+P.block.astype(str); P[['on','off','amp']]=P[['on','off','amp']].astype(float)
print('paper blocks',P.blk.nunique(), 'duplicate rows',int(P.duplicated(['blk','eye','on','off']).sum())); rep(P,'PAPER all'); 
for a,k in P.groupby('animal'): rep(k,'  '+str(a))
print('span min per block',P.groupby('blk').on.agg(lambda v:(v.max()-v.min())/6e4).round(1).to_dict()); print('events/min/eye',{b:round(len(k)/2/((k.on.max()-k.on.min())/6e4),1) for b,k in P.groupby('blk')})
