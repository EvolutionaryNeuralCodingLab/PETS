from video import *; import io,contextlib
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
with contextlib.redirect_stdout(io.StringIO()): d=load('PV_288')
t0=d.left.ms_axis.iloc[0]; s=d.all_saccades; E=s[s.eye=='L']
fig=plt.figure(figsize=(13,7.6)); gs=fig.add_gridspec(2,2,height_ratios=[1,1],hspace=.5,wspace=.22)
def tr(ax,a,b,title):
    q=d.left[(d.left.ms_axis>=t0+a*1e3)&(d.left.ms_axis<t0+b*1e3)]; ax.plot((q.ms_axis-t0)/1e3,q.k_phi,'-o',ms=3,lw=1.4,color='#2a5d8f')
    e=E[(E.saccade_on_ms>=t0+a*1e3)&(E.saccade_on_ms<t0+b*1e3)]; y0,y1=ax.get_ylim(); ax.set_ylim(y0,y1+.16*(y1-y0))
    for o in e.saccade_on_ms: ax.axvline((o-t0)/1e3,color='#d1495b',lw=1.1,alpha=.8)
    ax.set_title(f'{title}: {len(e)} "saccades"',loc='left',fontsize=12); ax.set_xlabel('seconds into block'); ax.set_ylabel('left eye, horizontal (deg)'); return len(e)
print(tr(fig.add_subplot(gs[0,0]),656.0,657.2,'One movement out and back'), tr(fig.add_subplot(gs[0,1]),60.2,63.2,'Animal moving, eye half closed'))
ax=fig.add_subplot(gs[1,:]); lab=['Saccades reported','One per fast stretch\n(no splitting at turns)','One per movement\n(pieces < 100 ms apart joined)','...with clean tracking']; a=[(111.4+109.9)/2,(67.0+68.7)/2,(33.3+34.7)/2,(20.4+22.1)/2]; b=[(29.9+28.5)/2,(22.8+24.1)/2,(13.3+14.0)/2,(10.6+7.8)/2]
y=np.arange(4); ax.barh(y-.19,a,.36,color='#2a5d8f',label='PV_288 block 011'); ax.barh(y+.19,b,.36,color='#9db8d2',label='PV_143 block 001')
for i in y: ax.text(a[i]+1,i-.19,f'{a[i]:.0f}',va='center'); ax.text(b[i]+1,i+.19,f'{b[i]:.0f}',va='center')
ax.set_yticks(y,lab); ax.invert_yaxis(); ax.set_xlabel('events per minute, per eye'); ax.legend(frameon=False,loc='lower right'); ax.set_title('Where the count goes',loc='left',fontsize=12)
fig.savefig('out/why_so_many_saccades.png',dpi=110,bbox_inches='tight')
