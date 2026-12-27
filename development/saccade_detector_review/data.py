"""Loads the two sample blocks read-only and caches the traces and the current events in out/."""
import warnings; warnings.filterwarnings('ignore')
import io, contextlib, pickle, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; OLD=HERE.parent/'saccade_count_check'
sys.path.append(str(OLD))
def get(an):
    p=HERE/'out'/f'{an}.pkl'
    if p.exists(): return pickle.load(open(p,'rb'))
    from base import load
    with contextlib.redirect_stdout(io.StringIO()): d=load(an)
    r=dict(L=d.left,R=d.right,ev=d.all_saccades,frame_ms=d.frame_ms); pickle.dump(r,open(p,'wb')); return r
