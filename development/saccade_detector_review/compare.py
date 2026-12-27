from proposed import *
def rate(d,**k): return sum(len(detect(d[e],**k)[0]) for e in'LR')/2/mins(d)
D={an:get(an) for an in('PV_288','PV_143')}; one=lambda **k:{**OFF,'join':-1,**k}
T=[('current detector',None),('size measured from before the jump (fast frames only)',one()),
 (' + speed per video frame',one(skip=True)),(' + no lost frame beside it',one(gap=1)),(' + no pupil-size jump',one(dia=.08)),(' + no one-frame spike',one(spike=True)),
 (' + returns within 50 ms, weaker',one(settle=50,ret_only=True)),(' + returns within 100 ms, weaker',one(settle=100,ret_only=True)),(' + anything weaker within 100 ms',one(settle=100)),
 ('all tracking checks',one(skip=True,gap=1,back=100.,dia=.08,spike=True)),
 ('returns 100 ms, no tracking checks',one(settle=100,ret_only=True,join=1)),('all, returns only 50 ms',dict(settle=50,ret_only=True)),('all, returns only 100 ms',dict(ret_only=True)),('ALL, 100 ms (proposed)',{})]
for n,k in T: print(f'{n:58s}',*[f"{len(D[a]['ev'])/2/mins(D[a]) if k is None else rate(D[a],**k):7.1f}" for a in D])
for a in D:
    Q=pd.concat([detect(D[a][e])[0] for e in'LR']); p=pd.concat([detect(D[a][e])[1] for e in'LR']); m=2*mins(D[a]); print(a,'proposed',len(Q),'kinds/min',(Q.kind.value_counts()/m).round(1).to_dict(),'pieces/min by fate',(p.why.replace('','kept').value_counts()/m).round(1).to_dict(),'median size',Q.amp.median().round(1))
print('--- sensitivity (per min per eye; one setting changed at a time)')
for key,vals in dict(thr=[.4,.6,.8,1,1.5,2,3],turn=[45,60,90,120,150],min_amp=[.5,1,1.5,2,3],settle=[0,33,50,67,100,133,150,200,250,300],gap=[None,0,1,2,3,5],back=[0,50,100,150,200],dia=[None,.2,.12,.08,.05,.03],join=[0,1,2,3]).items():
    for a in D: print(f'{key:8s}{a}',' '.join(f'{v}:{rate(D[a],**{key:v}):.1f}' for v in vals))
h={}
for a in D:
    print(a,'held per min, keep=',' '.join(f"{k}:{sum((detect(D[a][e],keep=k)[0].kind=='held').sum() for e in 'LR')/2/mins(D[a]):.1f}" for k in(.25,.4,.5,.6,.75)),'| still noise: median speed',np.round([np.nanmedian(D[a][e].angular_speed_r) for e in'LR'],3))

for a in D:
    for lab,k in(('mild  (thr 0.8, 50 ms, returns only)',dict(settle=50,ret_only=True)),('strict (thr 1.0, 150 ms, pupil 5%)',dict(thr=1,settle=150,dia=.05))): print(a,lab,round(rate(D[a],**k),1))
    print(a,'noise: 6 x robust sd of still speed (deg/frame)',[round(6*float(np.nanmedian(np.abs(np.diff(D[a][e].k_phi)-np.nanmedian(np.diff(D[a][e].k_phi)))))*1.4826,2) for e in'LR'])
