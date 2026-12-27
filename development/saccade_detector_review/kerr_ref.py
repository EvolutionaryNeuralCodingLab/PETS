"""Nimrod's note 10: how much does the chosen Kerr reference point change angles, and so the count of fast movements?"""
from proposed import *
from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync
H=Path.home()/'sample_data'; B={'PV_288':'PV_288/2026_06_15/block_011','PV_143':'PV_143/2025_11_08/block_001'}
for an in B:
    d=get(an); R=pd.read_csv(H/B[an]/'analysis/self_kerr_refs.csv').iloc[0]
    for e in'LR':
        x=d[e]; k=e.lower(); rx,ry=R[f'kerr_ref_{k}_x'],R[f'kerr_ref_{k}_y']; res={}
        def go(dx,dy):
            f,o=BlockSync.kerr(x[['OE_timestamp','eye_frame','ms_axis','center_x','center_y','ratio2','major_ax','minor_ax']],rx+dx,ry+dy); v=np.hypot(o.phi.diff(),o.theta.diff()).to_numpy(); return f,len(runs(v>.8))/mins(d),np.nanpercentile(o.phi,95)-np.nanpercentile(o.phi,5),np.nanmedian(np.abs(o.phi-x.k_phi))
        f0,n0,s0,diff=go(0,0); print(an,e,'saved ref',(rx,ry),'median pupil centre',(round(x.center_x.median()),round(x.center_y.median())),'pixels per radian',round(f0,1),'| recomputed angle differs from saved by',round(diff,3))
        for r in(10,20,40):
            z=np.array([go(r*np.cos(a),r*np.sin(a))[:3] for a in np.arange(0,2*np.pi,np.pi/4)]); print(f'   ref moved {r} px: scale x{(f0/z[:,0]).min():.2f} to x{(f0/z[:,0]).max():.2f}, fast stretches/min {n0:.0f} -> {z[:,1].min():.0f} to {z[:,1].max():.0f}, phi span {s0:.0f} -> {z[:,2].min():.0f} to {z[:,2].max():.0f}')
