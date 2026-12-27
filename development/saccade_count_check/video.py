from base import *
import cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
V={}
def vid(an,eye):
    d=B[an][0]/'eye_videos'/(eye+'E'); r=[p for p in d.rglob('*.mp4') if 'DLC' not in p.name]; assert len(r)==1,r; return str(r[0])
def dlc(an,eye):
    p=next((B[an][0]/'eye_videos'/(eye+'E')).rglob('*950000.csv')); x=pd.read_csv(p,header=[1,2],index_col=0); return x
if __name__=='__main__':
    import io,contextlib
    for an,t in(('PV_288',(60.35,60.8,61.2,61.6,63.0,656.2,656.42,656.8,185.15,186.0)),('PV_143',(671.6,672.3,673.0,673.5,674.2,662.0,662.2,297.0,297.5,316.0))):
        with contextlib.redirect_stdout(io.StringIO()): d=load(an)
        fig,ax=plt.subplots(2,10,figsize=(24,5))
        for r,(eye,df) in enumerate((('L',d.left),('R',d.right))):
            c=cv2.VideoCapture(vid(an,eye)); t0=df.ms_axis.iloc[0]
            for k,x in enumerate(t):
                i=int(np.argmin(np.abs(df.ms_axis-t0-x*1e3))); q=df.iloc[i]; f=q.eye_frame
                if np.isfinite(f):
                    c.set(cv2.CAP_PROP_POS_FRAMES,int(f)); ok,im=c.read(); ax[r,k].imshow(im[...,0],cmap='gray')
                    ax[r,k].plot(q.center_x,q.center_y,'r+')
                ax[r,k].set_title(f'{eye} {x}s f{f}',fontsize=8); ax[r,k].axis('off')
        plt.tight_layout(); plt.savefig(f'out/{an}_fr.png',dpi=60)
        x=dlc(an,'L'); print(an,x.shape,sorted(set(x.columns.get_level_values(0))), c.get(3),c.get(4))
