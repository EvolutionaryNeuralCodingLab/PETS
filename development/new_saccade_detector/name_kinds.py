"""Stage 4 on one sample block: the kinds, how they hold up, and what the limits do.
PYTHONPATH=src:tests python development/new_saccade_detector/name_kinds.py PV_288"""
import dataclasses, json, sys
import numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import clean
from kerr import moved_reference
from eye_tracking_system_tools.analysis import eye_movement_kinds as kinds, eye_movements as em
from eye_tracking_system_tools.analysis.head_turn import Head, Link, load_head

animal = sys.argv[1]; s = em.load_settings(); r = old.detect(animal); head = load_head(old.block_path(animal)); eyes = clean(animal)
m, samples = kinds.find_and_name(eyes["L"], eyes["R"], head, s); out = old.REPO / "outputs/new_saccade_detector"; out.mkdir(parents=True, exist_ok=True)
m.to_pickle(out / f"{animal}_movements.pkl"); samples.to_pickle(out / f"{animal}_samples.pkl")
minutes = (r.left.ms_axis.iloc[-1] - r.left.ms_axis.iloc[0]) / 6e4; good = m[m.quality.isin(["good"])]
show = lambda x: x.reindex([k for k in kinds.KINDS if k in x.index]).fillna(0)
print("=====", animal, "per minute, 1 deg or more (artifact and suspect: any size)")
q = m[m.quality != "small"]; print(show((pd.crosstab(q.kind, [q.eye, np.where(q.crosses_threshold, "fast", "slow")]) / minutes).round(1)).to_string())
print("medians:"); print(show(good.groupby("kind")[["size_deg", "top_speed_deg_s", "duration_ms"]].median().round(1)).to_string())
print("saccades, how with the head, per minute per eye:", (good[good.kind == "saccade"]["head"].value_counts() / minutes / 2).round(1).to_dict())
print("unclear, why:", (good[good.kind == "unclear"].why.value_counts() / minutes / 2).round(1).to_dict())
print("other eye, share of good ones by kind:"); print(show(pd.crosstab(good.kind, good.other_eye, normalize="index").round(2)).to_string())
k = lambda x: (x[x.quality == "good"].kind.value_counts() / minutes / 2).round(0).astype(int).to_dict()
for name, vs in (("compensation_least_share", (0, .25, .5)), ("head_turns_deg", (.25, .5, 1.)), ("with_or_against_deg", (45., 60., 75.)), ("return_within_ms", (50., 100., 200.))):
    if head is None and name != "return_within_ms": continue
    for v in vs: print(f"  if {name} is {v}:", k(kinds.decide(m, dataclasses.replace(s, **{name: v}))))
found = {}
if head is not None:
    for e, x in eyes.items(): L = Link(x, m[m.eye == e], head); found.setdefault("explains", {})[e] = round(float(L.explained()), 2); print(e, "link learned on", L.n, "windows; explains", round(L.explained(), 2), "of slow movement elsewhere in the block")
    # by chance: the same movements, the same link, the head's turn taken from another time
    z = []; span = head.ms[-1] - head.ms[0] - 3000
    for off in np.arange(1, 13) * 55e3:
        w = good.copy()
        for e, x in eyes.items():
            i = w.eye == e; g = w[i]; L = Link(x, m[m.eye == e], head); t0 = (g.before_ms.to_numpy() - head.ms[0] + off) % span + head.ms[0]
            turn, up = L.compensation(t0, t0 + (g.end_ms - g.before_ms).to_numpy()); w.loc[i, "head_turn_deg"] = turn; w.loc[i, "angle_to_compensation_deg"] = em._turn(em._angle(up), g.direction_deg); w.loc[i, "compensation_share"] = np.hypot(*up.T) / g.size_deg
        w = kinds.decide(w, s); z.append([(w.kind == "compensation").mean(), ((w.kind == "saccade") & (w["head"] == "with")).mean()])
    found["compensation"] = [round(float((good.kind == "compensation").mean()), 2), round(float(np.mean(z, 0)[0]), 2)]; (out / f"{animal}_link.json").write_text(json.dumps(found))
    print("share of good ones called compensation:", round((good.kind == "compensation").mean(), 3), "by chance", np.mean(z, 0)[0].round(3), "| saccade with the head:", round(((good.kind == "saccade") & (good["head"] == "with")).mean(), 3), "by chance", np.mean(z, 0)[1].round(3))
    # what the rule for blocks without head data gives here, where the answer is known
    w = kinds.decide(good.assign(angle_to_compensation_deg=np.nan), s); b = good[w.kind == "return, head unknown"]
    print("called a return if the head were unknown:", round(len(b) / minutes / 2, 1), "per minute per eye; with head data they are", b.kind.value_counts(normalize=True).round(2).to_dict())
for d in (10, 20):
    z = []
    for w in np.arange(8) * np.pi / 4:
        x = [moved_reference(t, d * np.cos(w), d * np.sin(w))[0] for t in eyes.values()]; z.append(k(kinds.find_and_name(*x, head, s)[0]))
    z = pd.DataFrame(z).fillna(0).astype(int); print(f"Kerr reference {d} px off, good per minute per eye:", {c: f"{z[c].min()} to {z[c].max()}" for c in z})
