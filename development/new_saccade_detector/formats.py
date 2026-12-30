"""How long each file format takes, and what survives it, on this detector's real tables. Writes formats.json.
PYTHONPATH=src:tests python development/new_saccade_detector/formats.py"""
import importlib.util, json, tempfile, time, uuid
from pathlib import Path
import numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT
from eye_tracking_system_tools.annotation.shared.models import AnnotationEvent

a = "PV_288"; oldt = old.detect(a).all_saccades; m = pd.read_pickle(OUT / f"{a}_movements.pkl"); s = pd.read_pickle(OUT / f"{a}_samples.pkl"); T = Path(tempfile.mkdtemp()); R = {}
def best(f, n=7):
    t = []
    for _ in range(n): z = time.perf_counter(); f(); t.append(time.perf_counter() - z)
    return round(min(t) * 1000, 1)
clean = lambda t: json.loads(t.to_json(orient="records", double_precision=10))
def nested():  # one event a movement, its frames inside it, as an annotation file would hold them
    g = {k: v.drop(columns=["eye", "movement"]).to_dict("list") for k, v in s.groupby(["eye", "movement"])}; ev = clean(m)
    for e in ev: e["id"] = str(uuid.uuid4()); e["event_type"] = "eye movement"; e["samples"] = json.loads(json.dumps({k: [None if isinstance(x, float) and x != x else x for x in np.array(v).tolist()] for k, v in g[e["eye"], e["movement"]].items()}))
    return {"schema_version": 1, "events": ev}
doc = nested(); arrow = importlib.util.find_spec("pyarrow") is not None
def run(name, write, read, files): write(); R[name] = dict(write=best(write, 4), read=best(read), kb=round(sum((T / f).stat().st_size for f in files) / 1024))
def w(f, d, **k): (T / f).write_text(json.dumps(d, **k))
run("old table: CSV", lambda: oldt.drop(columns=[c for c in oldt if "profile" in c]).to_csv(T / "o.csv", index=False), lambda: pd.read_csv(T / "o.csv"), ["o.csv"])
run("old table: pickle", lambda: oldt.to_pickle(T / "o.pkl"), lambda: pd.read_pickle(T / "o.pkl"), ["o.pkl"])
run("new, both tables: CSV", lambda: (m.to_csv(T / "m.csv", index=False), s.to_csv(T / "s.csv", index=False)), lambda: (pd.read_csv(T / "m.csv"), pd.read_csv(T / "s.csv")), ["m.csv", "s.csv"])
run("new, both tables: pickle", lambda: (m.to_pickle(T / "m.pkl"), s.to_pickle(T / "s.pkl")), lambda: (pd.read_pickle(T / "m.pkl"), pd.read_pickle(T / "s.pkl")), ["m.pkl", "s.pkl"])
if arrow: run("new, both tables: Parquet", lambda: (m.to_parquet(T / "m.pq"), s.to_parquet(T / "s.pq")), lambda: (pd.read_parquet(T / "m.pq"), pd.read_parquet(T / "s.pq")), ["m.pq", "s.pq"])
run("new, movements only: CSV", lambda: m.to_csv(T / "m1.csv", index=False), lambda: pd.read_csv(T / "m1.csv"), ["m1.csv"])
run("new, movements only: JSON, one event each", lambda: w("m1.json", {"events": clean(m)}, indent=2), lambda: pd.DataFrame(json.loads((T / "m1.json").read_text())["events"]), ["m1.json"])
def back(): e = json.loads((T / "n.json").read_text())["events"]; return pd.DataFrame([{k: v for k, v in x.items() if k != "samples"} for x in e]), pd.concat([pd.DataFrame(x["samples"]) for x in e])
run("new, frames inside each event: JSON", lambda: w("n.json", nested(), indent=2), back, ["n.json"])
r1, rj, rp = pd.read_csv(T / "m.csv"), pd.DataFrame(json.loads((T / "m1.json").read_text())["events"]), pd.read_parquet(T / "m.pq") if arrow else None
num = [c for c in m if pd.api.types.is_float_dtype(m[c])]; err = lambda t: float(np.nanmax(np.abs(t[num].astype(float).to_numpy() - m[num].to_numpy())))
kept = lambda t: sorted(c for c in m if str(t[c].dtype) != str(m[c].dtype)); J = dict(block=a, movements=len(m), samples=len(s), old=len(oldt), formats=R, lost=dict(CSV=[err(r1), kept(r1)], JSON=[err(rj), kept(rj)], **({"Parquet": [err(rp), kept(rp)]} if arrow else {})), parquet=arrow)
# one correction by hand: how much of the file changes
x = (T / "m1.json").read_text().splitlines(); c = (T / "m1.csv").read_text().splitlines(); J["lines"] = dict(json=len(x), csv=len(c)); e = AnnotationEvent("saccade", 1000.0, 990.0, 1010.0); J["annotation_event"] = e.to_dict()
json.dump(J, open(OUT / "formats.json", "w")); print(pd.DataFrame(R).T.to_string()); print({k: v for k, v in J.items() if k != "formats"})
