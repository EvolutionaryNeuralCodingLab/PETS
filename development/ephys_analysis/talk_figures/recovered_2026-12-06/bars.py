import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
b=["013","015","016","017","018","019"]; on=[16.2,26.8,37.6,19.8,28.0,29.5]; off=[19.4,28.5,47.2,20.8,27.5,31.0]
fig,ax=plt.subplots(figsize=(5,3.4))
for i,(a,c) in enumerate(zip(on,off)):
    ax.plot([0,1],[c,a],color="#999999",lw=1.2,marker="o",ms=5,mfc="white")
    ax.text(1.06,a,b[i],va="center",fontsize=8,color="#666666")
ax.plot([0,1],[np.mean(off),np.mean(on)],color="#E87722",lw=3,marker="o",ms=8)
ax.set_xticks([0,1],["bugs off","bugs on"]); ax.set_xlim(-.3,1.3); ax.set_ylabel("saccades / min")
for sp in ("top","right"): ax.spines[sp].set_visible(False)
ax.set_title("PV_210 day 3, per block · preliminary",fontsize=9,loc="left")
fig.tight_layout(); fig.savefig("/Users/nimi/Projects/PETS/outputs/talk_2026_12_07/figures/saccade_rate_bugs_on_off_d3.png",dpi=200)
