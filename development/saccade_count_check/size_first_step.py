from base import *; import io,contextlib
for an in B:
    with contextlib.redirect_stdout(io.StringIO()): d=load(an)
    for eye,df in(('L',d.left),('R',d.right)):
        e=d.all_saccades[(d.all_saccades.eye==eye)&d.all_saccades.net_angular_disp.notna()]; P=df[['k_phi','k_theta']].to_numpy(float); a=e.saccade_start_ind.to_numpy(); b=e.saccade_end_ind.to_numpy()
        first=np.array([not (np.isfinite(df.angular_speed_r.iloc[i-1]) and df.angular_speed_r.iloc[i-1]>.8) for i in a]); full=np.hypot(*(P[b]-P[a-1]).T); q=first&np.isfinite(full); r=e.net_angular_disp.to_numpy()
        print(an,eye,'first-of-stretch n',q.sum(),'reported median',np.median(r[q]).round(2),'incl. first step',np.median(full[q]).round(2),'missing share median',np.median(1-r[q]/full[q]).round(2))
        v=df.angular_speed_r.to_numpy(float); ab=np.isfinite(v)&(v>.8); one=sum(1 for i in a if ab[i] and not ab[i+1:i+2].any() and not ab[i-1]); print('   events made of a single fast frame',one,'of',len(e))
