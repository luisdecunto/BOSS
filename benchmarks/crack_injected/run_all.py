"""Exact limits, then the experiments of Tanikella et al. with the solid from solid.npz (FEniCSx or GetFEM). python run_all.py"""
import csv, json, os
import numpy as np
from scipy.interpolate import PchipInterpolator
from inject import *
D = os.environ["BOSS_DATA"]+"/"; rd = lambda f: [{k: float(v) for k, v in r.items()} for r in csv.DictReader(l for l in open(D+f) if l[0] != "#")]; d = np.load("solid.npz"); x, C, k = d["x"], d["C"], d["k"]; out = {}
# exact: uniform pressure; no viscosity; no toughness (the published limit holds for K' -> 0, here K' = 0.38)
out["opening_error"] = float(np.abs(C.sum(1)-exact_opening(x)).max()/(8/np.pi)); out["intensity"], out["intensity_exact"] = float(k.sum()), 2/np.sqrt(np.pi)
r = grow(x, C, k, 1., 1e-6, 1., 1., 1e9, 1., t0=1e-4, per_decade=30); out["thin"], out["thin_exact"] = r["R"][-1], float(tough(1., 1., 1.)); r = grow(x, C, k, 1., 1/12, .12, 1., 1e9, 1., t0=1e-4, per_decade=25); out["thick"], out["thick_exact"] = r["R"][-1], float(viscous(1., 1/12, 1., 1.)); print({a: b for a, b in out.items()})
GF = 1.; X, M, P = rd("experiments.csv"), rd("radius.csv"), rd("profiles.csv"); keep = lambda r: {a: np.round(np.array(r[a])[::3], 9).tolist() for a in ("t", "R", "w0")}; out["experiments"] = []
for e in X:                                                   # all the oil goes into the crack
    i = int(e["experiment"]); m = np.array([(q["t_s"], q["R_mm"]) for q in M if q["experiment"] == i]); Ep = e["E_kPa"]*1e3/.75; q, v = e["Q_ml_min"]*1e-6/60, e["V_ml"]*1e-6; r = grow(x, C, k, Ep, e["mu_Pas"], np.sqrt(2*GF*Ep), q, v, 1100, t0=2e-3*v/q, R0=m[0, 1]*1e-3, per_decade=30); end = float(m[-3:, 1].mean()); out["experiments"].append(dict(experiment=i, stop=v/q, end=r["R"][-1]*1e3, end_measured=end, **keep(r))); print(i, "end %.1f mm, measured %.1f" % (r["R"][-1]*1e3, end))
out["end_error_injected"] = float(np.mean([e["end"]/e["end_measured"]-1 for e in out["experiments"]]))
# experiment 3 with the volume that was measured in the crack
Ep = 88e3/.75; tv = np.array([0]+[q["t_s"] for q in P]); vv = np.array([0]+[q["in_crack_ml"] for q in P])*1e-6; vv[4:] = vv[4:].mean(); V = PchipInterpolator(tv, vv); f = lambda t: float(V(min(t, tv[-1]))); m = np.array([(q["t_s"], q["R_mm"]) for q in M if q["experiment"] == 3]); r = grow(x, C, k, Ep, 10.3, np.sqrt(2*GF*Ep), f(.2)/.2, 1e9, tv[-1], t0=.2, R0=m[0, 1]*1e-3, per_decade=50, volume=f)
np.savez_compressed("fields_inject.npz", x=x, t=r["t"], R=r["R"], w=np.array(r["all"])); t, R, w = np.array(r["t"]), np.array(r["R"])*1e3, np.array(r["w0"])*1e3; late = m[:, 0] > 5; c = np.interp(m[:, 0], t, R); out["real_volume"] = dict(mean_error=float(np.abs(c/m[:, 1]-1)[late].mean()), end=float(R[-1]), end_measured=[P[-1]["R_mm"], float(m[-3:, 1].mean())], thick=float(w[-1]), thick_measured=P[-1]["thickest_mm"], volume=vv.tolist(), volume_t=tv.tolist(), profile=(np.array(r["w"])*1e3).tolist(), **keep(r)); out["x"] = x.tolist(); print({a: b for a, b in out["real_volume"].items() if not isinstance(b, list)}); json.dump(out, open("injected.json", "w"))
