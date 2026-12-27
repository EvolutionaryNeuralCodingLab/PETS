# independent of DLC: dark-pupil blob per frame + skin (camera) shift per frame
import sys; from video import *
an,eye=sys.argv[1:3]; cv2.setNumThreads(2)
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): d=load(an)
df=d.left if eye=='L' else d.right
mx,my=df.center_x.median(),df.center_y.median(); D=df.major_ax.median()*2; h=int(max(110,1.9*D))
x0,x1=int(max(0,mx-h)),int(min(640,mx+h)); y0,y1=int(max(0,my-h*.8)),int(min(480,my+h*.8))
c=cv2.VideoCapture(vid(an,eye)); prev=None; pts=None; out=[]; i=-1
while True:
    ok,im=c.read()
    if not ok: break
    i+=1; g=im[...,0]; roi=cv2.medianBlur(g[y0:y1,x0:x1],5)
    lo,mid=np.percentile(roi[::4,::4],[1,50]); m=(roi<lo+.28*(mid-lo)).astype(np.uint8)
    n,lab,st,ce=cv2.connectedComponentsWithStats(m)
    bx=by=ar=sol=np.nan
    if n>1:
        k=1+np.argmax(st[1:,4]); bx,by=ce[k]; bx+=x0; by+=y0; ar=st[k,4]; sol=ar/(st[k,2]*st[k,3])
    s=g[::2,::2]; sx=sy=np.nan
    if prev is not None:
        if i%30==1 or pts is None or len(pts)<8:
            mk=np.full(s.shape,255,np.uint8); cv2.ellipse(mk,(int(mx/2),int(my/2)),(int(h*.62),int(h*.5)),0,0,360,0,-1)
            pts=cv2.goodFeaturesToTrack(prev,60,.01,8,mask=mk)
        if pts is not None and len(pts)>=5:
            q,ok2,_=cv2.calcOpticalFlowPyrLK(prev,s,pts,None,winSize=(15,15),maxLevel=2); o=ok2[:,0]==1
            if o.sum()>=5: sx,sy=2*np.median((q-pts)[o,0],0); pts=q[o]
            else: pts=None
    prev=s; out.append((i,bx,by,ar,sol,lo,mid,sx,sy))
o=pd.DataFrame(out,columns='f bx by area fill lo mid sx sy'.split()); o.to_pickle(f'out/ind_{an}_{eye}.pkl'); print(an,eye,len(o),'roi',x0,x1,y0,y1,'halfwidth pupil',D/2, o.area.describe().round(0).to_dict())
