from proposed import *
for an in('PV_288','PV_143'):
    d=get(an); m=2*mins(d); Q={e:detect(d[e]) for e in'LR'}; print('=====',an,'events/min',round(sum(len(Q[e][0]) for e in'LR')/m,1), pd.concat([Q[e][0].kind for e in'LR']).value_counts().div(m).round(1).to_dict())
    pr=[]
    for a,b in(('L','R'),('R','L')):
        t=Q[a][0].a.to_numpy(); o=Q[b][1]; k=Q[b][0]; pr.append([[np.min(np.abs(z.a.to_numpy()-u))<=2 for u in t] for z in(k,o)]+[[bool(((o.a<=z.b+2)&(o.b>=z.a-2)).any()) for z in Q[a][0].itertuples()]]+[[bool(np.isnan(d[b].k_phi.to_numpy()[max(0,u-2):u+4]).any()) for u in t]])
    pr=[np.concatenate([pr[0][i],pr[1][i]]) for i in range(4)]; print(' partner: kept event',pr[0].mean().round(2),'any piece same onset',pr[1].mean().round(2),'any piece overlapping',pr[2].mean().round(2),'| other eye untracked then',pr[3].mean().round(2),'| no overlap though tracked',(~pr[2]&~pr[3]).mean().round(2))
    for e in'LR':
        x=d[e]; q,p=Q[e]; ev=d['ev'][d['ev'].eye==e]; A,B=ev.saccade_start_ind.to_numpy(int),ev.saccade_end_ind.to_numpy(int); P=x[['k_phi','k_theta']].to_numpy(float); L=dict(good=[],ret=[],missed=[],slow=[])
        for r in q.itertuples():
            a,b=r.a,r.b
            if a<30 or b+40>len(x) or np.isnan(P[a-25:b+35]).any(): continue
            n=((A<=b+12)&(B>=a-2)).sum(); near=((p.b>a-20)&(p.a<b+30)).sum(); s=round(a*FR/1e3,2)
            if r.kind=='held' and r.kept>.8 and n==1 and near==1 and r.amp>4: L['good'].append((s,round(r.amp,1)))
            if r.kind=='returned' and r.kept<.3 and n>=2 and r.amp>5: L['ret'].append((s,int(n),near))
            if n==0 and r.amp>2: L['missed'].append((s,round(r.amp,1),r.kind,near))
            if n==1:
                i=np.where((A<=b+12)&(B>=a-2))[0][0]
                if ev.net_angular_disp.iloc[i]<.35*r.amp and near<=2 and r.amp>2: L['slow'].append((s,round(ev.net_angular_disp.iloc[i],2),round(r.amp,1)))
        print(e,{k:(len(v),v[:7]) for k,v in L.items()})
