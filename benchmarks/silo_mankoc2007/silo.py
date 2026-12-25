"""Flat silo, one layer of beads. Units: bead diameter 1 (1 mm), gravity 1, bead mass 1; so one unit of time is sqrt(1 mm / g) = 0.0101 s. Shared by the tools: sizes, start, measurement, comparison."""
import csv, glob, json, os, sys, time
import numpy as np
WIDTH, GAP, N, MU, BOUNCE, UNIT = 100., 1.1, 10000, float(os.environ.get("MU", .22)), .7, np.sqrt(1e-3/9.81)
def measured(): return np.array([[float(v) for v in l] for l in csv.reader(q for q in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "mankoc2007.csv")) if q[0] not in "#o")])
def rain(n, seed=1): g = np.random.default_rng(seed); m = int(WIDTH/1.25)-1; i = np.arange(n); s = 1.25; return np.c_[(i % m-(m-1)/2)*s+g.uniform(-.1, .1, n), g.uniform(-.03, .03, n), .7+(i//m)*s+g.uniform(-.1, .1, n)]
def goal(D, small=2600): return 600, (4000 if D > 8 else small)          # beads that have left: start and end of the measurement
def result(D, t, out, wall, small=2600, **more):
    """t: times, out: number of beads that have left"""
    t, out = np.asarray(t), np.asarray(out); a, b = goal(D, small); k = (out >= a) & (out <= b); w = np.polyfit(t[k], out[k], 1)[0]/UNIT; e = np.linspace(a, min(b, out[k][-1]), 6); T = np.interp(e, out, t); parts = np.diff(e)/np.diff(T)/UNIT; M = measured(); r = dict(opening=D, flow=float(w), spread=float(parts.std(ddof=1)/np.sqrt(5)/w), measured=float(np.exp(np.interp(np.log(D), np.log(M[:, 0]), np.log(M[:, 1])))), wall=wall, t=t[::10].tolist(), out=out[::10].tolist(), mu=MU, **more); json.dump(r, open(f"run_{D:.2f}.json", "w")); print("RESULT", {k: v for k, v in r.items() if k not in ("t", "out")}, flush=True)
if __name__ == "__main__":          # python silo.py: put the runs together
    R = sorted((json.load(open(f)) for f in glob.glob("run_*.json")), key=lambda r: r["opening"]); d = {f"{r['opening']:.2f}": r for r in R}; json.dump(d, open("silo.json", "w")); [print(k, round(r["flow"]), "measured", round(r["measured"]), f"{r['flow']/r['measured']-1:+.1%} +- {r['spread']:.1%}") for k, r in d.items()]
