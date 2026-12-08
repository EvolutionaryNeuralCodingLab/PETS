import sys, numpy as np
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, decimate
sys.path.insert(0,"/Users/nimi/Projects/PETS/src")
from eye_tracking_system_tools.preprocessing.OERecording import OERecording
D=Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
_cache={}
def rec(b):
    if b not in _cache:
        p=list((D/f"block_{b}"/"oe_files").glob("*/Record Node 106"))[0]
        _cache[b]=OERecording(p)
    return _cache[b]
def windows(b, chans, starts_ms, win_ms, q=20, lp=200.0):
    """[ch, n, samples] µV, low-passed and decimated by q (20 kHz -> 1 kHz)."""
    r=rec(b); out=[]
    for i in range(0,len(starts_ms),200):
        d=r.get_data(list(chans), np.atleast_2d(np.asarray(starts_ms[i:i+200],float)), win_ms, convert_microvolts=True, return_timestamps=False, repress_output=True)
        out.append(np.asarray(d,float))
    d=np.concatenate(out,axis=1)
    sos=butter(4, lp, fs=20000, output="sos")
    d=sosfiltfilt(sos,d,axis=-1)[..., ::q]
    return d
