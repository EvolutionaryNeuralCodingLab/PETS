from proposed import *; import cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.argv=sys.argv[:1]; from video import vid
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}); COL=dict(held='#1b7f5c',returned='#4a90d9',unknown='#8a8a8a')
C=[('PV_143','R',61.25,.6,'1. Correct: one jump that holds',[-3,0,6,18]),('PV_288','L',54.5,.7,'2. One jump that drifts back, counted twice',[-3,2,8,18]),('PV_143','L',76.65,.8,'3. Same, counted three times',None),
 ('PV_143','R',317.55,.7,'4. Real one-frame jump, missed',[-3,0,6,18]),('PV_143','L',391.25,.7,'5. Counted once, but most of its size left out',None),('PV_288','L',200.95,.4,'6. Tracking lost mid-movement; marks have no true size',[2,5,8,12]),
 ('PV_288','L',61.55,1.3,'7. Tracking comes and goes: many marks, little to trust',[8,20,36,60]),('PV_143','L',672.05,.65,'8. Hard case: several movements close together',None)]
fig,ax=plt.subplots(len(C),2,figsize=(15,3.1*len(C)),gridspec_kw=dict(width_ratios=[1.25,1.15]))
for i,(an,e,t0,w,ti,fr) in enumerate(C):
    d=get(an); x=d[e]; q,p=detect(x); t=np.arange(len(x))*FR/1e3; k=(t>=t0)&(t<=t0+w); a=ax[i,0]; ms=(t-t0)*1e3; P=x[['k_phi','k_theta']].to_numpy(float)
    b0=np.nanmedian(P[k][:6],0); b0=np.where(np.isfinite(b0),b0,np.nanmedian(P[k],0)); Y=P-b0
    for c,col,l in((0,'#222222','horizontal (φ)'),(1,'#d9822b','vertical (θ)')): a.plot(ms[k],Y[k,c],'.-',color=col,ms=5,lw=1.1,label=l)
    lo,hi=np.nanmin(Y[k]),np.nanmax(Y[k]); r=max(hi-lo,1); a.set_ylim(lo-.08*r,hi+.62*r); y1,y2=hi+.42*r,hi+.17*r; h=.13*r; nc=np_=0
    for z in d['ev'][d['ev'].eye==e].itertuples():
        s,f=ms[int(z.saccade_start_ind)],ms[int(z.saccade_end_ind)]
        if f>0 and s<w*1e3: a.barh(y1,f-s-1.5,left=s,height=h,color='#c0392b',alpha=.8); nc+=s>=0; a.text((s+f)/2,y1,'no size' if np.isnan(z.net_angular_disp) else f'{z.net_angular_disp:.1f}°',ha='center',va='center',fontsize=6.5,color='w') if f-s>30 else None
    kind=dict(zip(zip(q.a,q.b),q.kind))
    for z in p[p.why!='small'].itertuples():
        s,f=ms[z.a-1],ms[z.b]
        if f>0 and s<w*1e3:
            K=kind.get((z.a,z.b)); np_+=(K is not None) and s>=0; a.barh(y2,max(f-s-1.5,6),left=s,height=h,color=COL[K] if K else 'white',edgecolor=COL[K] if K else '#777',hatch=None if K else '////',lw=.8)
            if K and f-s>30: a.text((s+f)/2,y2,f'{z.amp:.1f}°',ha='center',va='center',fontsize=6.5,color='w')
    a.set_xlim(0,w*1e3); a.set_title(f'{ti}   ({an}, {e} eye, {t0:.1f} s)',loc='left',fontsize=10.5,weight='bold'); a.set_ylabel('eye angle (°)')
    a.text(w*1e3*1.005,y1,f'now: {nc}',color='#c0392b',va='center',weight='bold'); a.text(w*1e3*1.005,y2,f'proposed: {np_}',color=COL['held'],va='center',weight='bold')
    B=ax[i,1]; B.axis('off')
    if fr:
        on=int(p[(p.a*FR/1e3>t0)].a.iloc[0]) if i<5 else int(np.where(k)[0][0]); c=cv2.VideoCapture(vid(an,e)); R=x.major_ax.median()*2.6; m=x[['center_x','center_y']].median().to_numpy(); T=[]
        for n,o in enumerate(fr):
            j=on+o; f=x.eye_frame.iloc[j]; ins=B.inset_axes([.07+.235*n,.05,.225,.8]); ins.axis('off')
            if not np.isfinite(f): ins.text(.5,.5,'no frame',ha='center'); continue
            c.set(cv2.CAP_PROP_POS_FRAMES,int(f)); im=c.read()[1][...,0]; g=im[int(max(0,m[1]-R)):int(m[1]+R),int(max(0,m[0]-R)):int(m[0]+R)]; v0,v1=np.percentile(g,[.5,99.5]); ins.imshow(g,cmap='gray',vmin=v0,vmax=v1); ins.axvline(min(R,m[0]),color='w',lw=.4,alpha=.5); ins.axhline(min(R,m[1]),color='w',lw=.4,alpha=.5)
            cx,cy=x.center_x.iloc[j]-max(0,m[0]-R),x.center_y.iloc[j]-max(0,m[1]-R)
            if np.isfinite(cx): ins.plot(cx,cy,'+',color='#ff4d4d',ms=11,mew=1.8)
            ins.set_title(f'{ms[j]:.0f} ms'+('' if np.isfinite(cx) else ', no pupil'),fontsize=9); a.axvline(ms[j],color='#999',lw=.7,ls=':')
ax[0,0].legend(loc='lower right',fontsize=8,frameon=False); ax[-1,0].set_xlabel('time in window (ms)')
fig.text(.01,.004,'Red: current marks with their reported size. Solid: proposed (green = position held, blue = eye went back, grey = cannot tell). Hatched: set aside, never deleted.\nRed cross: tracked pupil centre; white lines: the same place in every frame.',fontsize=9)
plt.tight_layout(rect=(0,.02,1,1)); plt.savefig('examples.png',dpi=95); plt.close()
fig,ax=plt.subplots(1,3,figsize=(16,4.6)); D={a:get(a) for a in('PV_288','PV_143')}; cc=dict(PV_288='#c0392b',PV_143='#2c5f9e')
for an in D:
    d=D[an]; G=[]
    for e in'LR':
        p=detect(d[e],settle=-1.,join=-1)[1].query('why==""'); q=p.shift(1); G.append(pd.DataFrame(dict(g=(p.a-q.b-1)*FR,o=(adiff(p.ang,q.ang)>90)&(p.pk<q.pk),b=q.amp>=1)))
    g=pd.concat(G); g=g[g.b]; E=[-1,1,18,35,52,101,151,251,501,1001,5001]; h=[g[(g.g>a)&(g.g<=b)].o for a,b in zip(E,E[1:])]; print(an,[(len(z),round(z.mean(),2)) for z in h]); ax[0].errorbar(range(len(h)),[z.mean() for z in h],[np.sqrt(z.mean()*(1-z.mean())/len(z)) for z in h],marker='o',color=cc[an],label=an,capsize=2)
    A=[]
    for e in'LR':
        p,P,v=pieces(d[e]); F=v>.8
        for z in p[p.amp>=3].itertuples():
            a,b=z.a,z.b
            if a<20 or b+40>=len(v) or F[a-12:a].any() or np.isnan(P[a-12:b+37]).any() or F[b+13:b+37].sum()>1: continue
            u=np.array([z.dx,z.dy])/z.amp; o=np.median(P[a-6:a],0); A.append(((P[b-8:b+37]-o)@u)/((P[b]-o)@u))
    A=np.array(A); T=np.arange(-8,37)*FR; ax[1].plot(T,np.median(A,0),color=cc[an],lw=2,label=f'{an} ({len(A)} jumps)'); ax[1].fill_between(T,*np.percentile(A,[25,75],0),color=cc[an],alpha=.15)
    S=[-1,17,33,50,67,83,100,125,150,200,250,300]; N=[sum(len(detect(d[e],settle=s)[0]) for e in'LR')/2/mins(d) for s in S]; ax[2].plot(np.maximum(S,0),N,'o-',color=cc[an],label=an); ax[2].axhline(len(d['ev'])/2/mins(d),color=cc[an],ls='--',lw=1); ax[2].text(300,len(d['ev'])/2/mins(d)+1.5,f"now {len(d['ev'])/2/mins(d):.0f}",color=cc[an],ha='right')
ax[0].set_xticks(range(10),['0','17','33','50','to 100','to 150','to 250','to 500','to 1000','to 5000'],rotation=35); ax[0].set_xlabel('gap after the previous movement (ms)'); ax[0].set_ylabel('share going back, and slower'); ax[0].set_ylim(0,1); ax[0].axvspan(-.4,4.4,color='#eee',zorder=0); ax[0].set_title('Up to ~100 ms, a movement depends\non the one before it',loc='left',weight='bold'); ax[0].legend(frameon=False)
ax[1].axhline(0,color='#999',lw=.7); ax[1].set_xlabel('time from the end of the fast part (ms)'); ax[1].set_ylabel('position, as a share of the jump'); ax[1].set_title('After a jump the eye drifts back\n(median and middle half)',loc='left',weight='bold'); ax[1].legend(frameon=False)
ax[2].set_ylim(0,120); ax[2].axvline(100,color='#999',ls=':'); ax[2].set_xlabel('settling time setting (ms)'); ax[2].set_ylabel('saccades per minute per eye'); ax[2].set_title('Proposed count against its main setting\n(dashed: current detector)',loc='left',weight='bold'); ax[2].legend(frameon=False,loc='center right')
plt.tight_layout(); plt.savefig('evidence.png',dpi=95)
