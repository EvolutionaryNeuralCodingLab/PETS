"""What is the drift back? (a) its speed profile against the jump's, (b) how far the HEAD really turned meanwhile (PV_288 gyro).
A movement that compensates for the head cannot be larger than the head's own rotation (gain about 1), whatever the axes."""
from proposed import *
from eye_tracking_system_tools.ephys_analysis.blocks import Block
from eye_tracking_system_tools.ephys_analysis.imu import imu_file
H=Path.home()/'sample_data'
def jumps(x,lone=True):
    q,p=detect(x); P=x[['k_phi','k_theta']].to_numpy(float); v=np.r_[np.nan,np.hypot(*np.diff(P,axis=0).T)]; out=[]
    for r in p[(p.why=='')&(p.amp>=2)].itertuples():
        a,b=r.a,r.b
        if a<20 or b+30>=len(v) or np.isnan(P[a-12:b+25]).any(): continue
        nx=p[(p.a>b)&(p.a<=b+24)&(p.why=='')]
        if lone and (len(nx) or (v[a-10:a]>.8).any()): continue
        u=np.array([r.dx,r.dy])/r.amp; y=(P-P[a-1])@u; w=y[b:b+19]; pk=b+int(np.argmax(w)); e=pk+int(np.argmin(y[pk:b+25])); back=y[pk]-y[e]; vb=-np.diff(y[pk:e+1]) if e>pk else np.array([0.])
        out.append(dict(a=a,b=b,pk=pk,e=e,amp=y[pk],vout=np.nanmax(v[a:b+1]),tout=(np.argmax(v[a:pk+1])+.5)/(pk-a+1),back=back,vback=vb.max(),dur=(e-pk)*FR,tback=(np.argmax(vb)+.5)/len(vb),half=(np.argmax(y[pk:e+1]<=y[pk]-back/2))*FR,lat=(np.argmax(y[pk:e+1]<y[pk]-.1*back)-1)*FR))
    return pd.DataFrame(out),P
if __name__=='__main__':
    b=Block(H,'PV_288','2026_06_15','011'); G=pd.read_csv(imu_file(b)); g=G['Gyro Vec'].str.strip('()').str.split(',',expand=True).astype(float).to_numpy()
    s=pd.read_csv(b.sync_csv,usecols=['Arena_frame','ms_axis']).dropna(); s=s[s.Arena_frame>=0].groupby('Arena_frame').ms_axis.first(); fr=np.arange(len(g)); k=np.isin(fr,s.index); th=s.loc[fr[k]].to_numpy(); g=g[k]; bias=np.median(g[np.linalg.norm(g,axis=1)<5],0); print('gyro step ms',np.median(np.diff(th)),'bias',bias.round(2),'speed pct 50,90,99',np.percentile(np.linalg.norm(g-bias,axis=1),[50,90,99]).round(1)); g=g-bias
    Th=np.vstack([[0]*3,np.cumsum((g[1:]+g[:-1])/2*np.diff(th)[:,None]/1e3,0)])
    def turn(t0,t1):                                   # largest net head rotation reached from the start of the window, with 50 ms slack for clock error
        m=(th>=t0-50)&(th<=t1+50); return np.linalg.norm(Th[m]-Th[m][0],axis=1).max() if m.sum()>1 else np.nan
    for an in('PV_288','PV_143'):
        d=get(an); J=[]
        for e in'LR':
            j,P=jumps(d[e]); j['eye']=e
            if an=='PV_288': t=d[e].ms_axis.to_numpy(float); j['hout']=[turn(t[r.a-1],t[r.pk]) for r in j.itertuples()]; j['hback']=[turn(t[r.pk],t[r.e]) for r in j.itertuples()]
            J.append(j)
        j=pd.concat(J); j.to_pickle(f'out/back_{an}.pkl'); r=j[(j.back>=1)&(j.back>=.25*j.amp)]
        print('=====',an,'lone jumps >=2 deg',len(j),'with a clear drift back',len(r)); print(' jump: size',r.amp.median().round(1),'peak deg/frame',r.vout.median().round(2),'| back: size',r.back.median().round(1),'peak',r.vback.median().round(2),'fast (>0.8) in',(r.vback>.8).mean().round(2),'half done after ms',r.half.median(),'duration',r.dur.median().round(0),'starts after ms',r.lat.median())
        print(' where the top speed falls (0 start, 1 end): jump',r.tout.median().round(2),'back',r.tback.median().round(2),'| back peak speed per deg',(r.vback/r.back).median().round(2),'jump',(r.vout/r.amp).median().round(2),'| rank corr back size~jump size',r.back.corr(r.amp,method='spearman').round(2))
        for lo,hi in((1,2),(2,4),(4,8),(8,20)):
            A=r[(r.amp>=lo)&(r.amp<hi)].vout; B=r[(r.back>=lo)&(r.back<hi)].vback; print(f'   size {lo}-{hi}: top speed jump {A.median():.2f} (n {len(A)}), back {B.median():.2f} (n {len(B)})')
        if an=='PV_288':
            for n,h,a in(('jump','hout','amp'),('drift back','hback','back')): z=r[h]/r[a]; print(f'   {n}: head turned median {r[h].median():.1f} deg while eye moved {r[a].median():.1f}; head turn at least as large as the eye movement in {(z>=1).mean():.2f}, under a quarter of it in {(z<.25).mean():.2f}')
            q=r.sort_values('hback'); n3=len(q)//3; print('   drift-back share of jump: head stillest third',(q.back/q.amp)[:n3].median().round(2),'(head turned',q.hback[:n3].median().round(1),') busiest third',(q.back/q.amp)[-n3:].median().round(2),'(head turned',q.hback[-n3:].median().round(1),')')
            # does head rotation predict the drift back's direction and size? 3 axes, held-out
            for ph,(c0,c1) in dict(jump=('a','pk'),back=('pk','e')).items():
                X=[];Y=[];E=[]
                for e in'LR':
                    P=d[e][['k_phi','k_theta']].to_numpy(float); t=d[e].ms_axis.to_numpy(float)
                    for z in r[r.eye==e].itertuples():
                        i0,i1=getattr(z,c0)-(c0=='a'),getattr(z,c1); f=lambda q:np.array([np.interp(q,th,Th[:,i]) for i in range(3)]); X.append(f(t[i1])-f(t[i0])); Y.append(P[i1]-P[i0]); E.append(e)
                X,Y,E=map(np.array,(X,Y,E)); R=[]
                for e in'LR':
                    m=E==e; Pd=np.zeros_like(Y[m]); id_=np.arange(m.sum())%5
                    for f in range(5): C=np.linalg.lstsq(X[m][id_!=f],Y[m][id_!=f],rcond=None)[0]; Pd[id_==f]=X[m][id_==f]@C
                    R.append(1-((Y[m]-Pd)**2).sum()/(Y[m]**2).sum())
                print('   share of',ph,'displacement predicted by head rotation (held out) L,R',np.round(R,2))
