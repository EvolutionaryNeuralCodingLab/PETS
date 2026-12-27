import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from pathlib import Path
S=Path("/private/tmp/claude-501/s/238741220207/scratchpad"); OUT=Path("/Users/nimi/Projects/PETS/outputs/talk_2026_12_07/lfp")
z=np.load(S/"strike_lfp.npz",allow_pickle=True); w=z["w"].astype(float); meta=z["meta"]  # [32, 15, 40000] at 1 kHz
t=(np.arange(w.shape[-1])-20000)/1000.0
w=w-np.median(w[...,:15000],axis=-1,keepdims=True)   # baseline: -20..-5 s
noise=np.median(np.abs(w[...,:15000]-np.median(w[...,:15000],-1,keepdims=True)),-1).mean(1)*1.4826  # robust sd per ch
avg=w.mean(1)
# representative: correlation of each channel's average (-5..+5 s) with the across-channel mean, penalising noise
mid=(t>-5)&(t<5); grand=avg[:,mid].mean(0)
corr=np.array([np.corrcoef(avg[c,mid],grand)[0,1] for c in range(32)])
score=corr/ (noise/np.median(noise))
ch=int(np.argmax(score))
print("noise µV per ch:",np.round(noise).astype(int).tolist()); print("corr:",np.round(corr,2).tolist()); print("chosen ch",ch+1)
sos=butter(2,5,fs=1000,output="sos"); slow=sosfiltfilt(sos,w,axis=-1)
lab=[f"{b} s{s}" for b,s,_ in meta]
fig,ax=plt.subplots(2,1,figsize=(13,12),gridspec_kw=dict(height_ratios=[3,1.1]),sharex=True)
x=w[ch]; off=np.percentile(np.abs(x),99)*1.6
for i in range(x.shape[0]):
    ax[0].plot(t,x[i]-i*off,color="#444444",lw=.4); ax[0].plot(t,slow[ch,i]-i*off,color="#E87722",lw=1)
    ax[0].text(-20.3,-i*off,lab[i],ha="right",va="center",fontsize=8)
ax[0].axvline(0,color="#1a9e3a",lw=1.5); ax[0].set_yticks([]); ax[0].set_title(f"PV_210 day 3: LFP on ch{ch+1} around each successful strike (n={x.shape[0]}). grey: LP 200 Hz · orange: LP 5 Hz. Spacing {off:.0f} µV",fontsize=11,loc="left")
for sp in ("top","right","left"): ax[0].spines[sp].set_visible(False)
m=x.mean(0); se=x.std(0)/np.sqrt(x.shape[0])
ax[1].fill_between(t,m-se,m+se,color="#bbbbbb",lw=0); ax[1].plot(t,m,color="#444444",lw=.6); ax[1].plot(t,slow[ch].mean(0),color="#E87722",lw=1.5)
ax[1].axvline(0,color="#1a9e3a",lw=1.5); ax[1].set_ylabel("µV (mean ± s.e.m.)"); ax[1].set_xlabel("time from strike [s]"); ax[1].set_xlim(-20,20)
for sp in ("top","right"): ax[1].spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(OUT/"strike_lfp_ch%d.png"%(ch+1),dpi=140); fig.savefig(OUT/"strike_lfp_ch%d.pdf"%(ch+1))
# all-channel view of the average, slow band, -5..+5
fig,ax=plt.subplots(figsize=(12,6)); sm=slow.mean(1)
im=ax.imshow(sm[:,mid],aspect="auto",extent=[-5,5,32.5,.5],cmap="RdBu_r",vmin=-np.percentile(np.abs(sm[:,mid]),99),vmax=np.percentile(np.abs(sm[:,mid]),99))
ax.axvline(0,color="k",lw=1); ax.set_xlabel("time from strike [s]"); ax.set_ylabel("channel"); plt.colorbar(im,label="µV (LP 5 Hz, mean of 15)")
ax.set_title("All channels, average around strikes (LP 5 Hz)",loc="left"); fig.tight_layout(); fig.savefig(OUT/"strike_lfp_all_channels.png",dpi=140)
# zoom -2..+2 s, 200 Hz band, average of all channels' peaks
for c in range(32):
    a=avg[c]; k=np.argmax(np.abs(a[(t>-2)&(t<2)])); 
print("per-ch avg peak in ±2 s (µV, s):",[(c+1,int(avg[c][(t>-2)&(t<2)][np.argmax(np.abs(avg[c][(t>-2)&(t<2)]))]),round(t[(t>-2)&(t<2)][np.argmax(np.abs(avg[c][(t>-2)&(t<2)]))],2)) for c in range(32)])
