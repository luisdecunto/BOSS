"""Mean distance between the computed melt front and the published ones, relative to the mean front position. Writes compare.json."""
import csv, glob, json, os
import numpy as np
D = os.environ["BLOSS_DATA"]; rd = lambda f: list(csv.DictReader(l for l in open(f"{D}/{f}") if l[0] != "#")); O = rd("front_okada1984.csv"); Z = rd("front_zimmerman.csv"); out = {}
a = lambda rows, k: np.array([float(r[k]) for r in rows])
for f in sorted(glob.glob("melt_flow_*.json")):
    r = json.load(open(f)); y = np.array(r["y"]); q = {}
    for t, x in ((40, r["front_40"]), (79, r["front_end"])):
        o = [k for k in O if int(k["time"]) == t]; ye, xe = a(o, "y"), a(o, "x"); d = np.interp(ye, y, x)-xe; q[f"experiment_{t}"] = float(np.abs(d).mean()/xe.mean()); q[f"experiment_bias_{t}"] = float(d.mean()/xe.mean())
        for s in "ab": xz = a(Z, f"{s}{t}"); q[f"paper_{s}_{t}"] = float(np.abs(np.interp(a(Z, "y"), y, x)-xz).mean()/xz.mean())
    out[f[10:-5]] = q; print(f[10:-5], {k: round(100*v, 1) for k, v in q.items()}, "top %.3f bottom %.3f" % (r["front_top"], r["front_bottom"]))
for s in "ab":                                            # the published calculations against the same experiment
    for t in (40, 79): o = [k for k in O if int(k["time"]) == t and .05 <= float(k["y"]) <= .95]; xe = a(o, "x"); d = np.interp(a(o, "y"), a(Z, "y"), a(Z, f"{s}{t}"))-xe; out[f"paper_{s}_experiment_{t}"] = float(np.abs(d).mean()/xe.mean())
print({k: round(100*v, 1) for k, v in out.items() if k.startswith("paper")}); json.dump(out, open("compare.json", "w"), indent=1)
