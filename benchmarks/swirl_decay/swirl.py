"""Taylor-Green vortex: a smooth pattern of swirls in a box breaks up into ever smaller ones and dies out. Re = 400. Shared by the tools: data, comparison.
Start: u = sin x cos y cos z, v = -cos x sin y cos z, w = 0. The flow stays mirror symmetric, so the box 0..pi in each direction with smooth walls is enough (an eighth of the full one)."""
import csv, json, os, time
import numpy as np
RE, END, OUT = 400., 12., .1; START = lambda x, y, z: (np.sin(x)*np.cos(y)*np.cos(z), -np.cos(x)*np.sin(y)*np.cos(z), 0*x)
def reference():
    """time, energy, enstrophy: own spectral calculation (spectral.py)"""
    f = os.path.join(os.environ.get("BLOSS_DATA", "data"), "spectral.csv"); r = np.array([[float(v) for v in l] for l in csv.reader(q for q in open(f) if q[0] not in "#t")]).T; return r[0], r[1], r[2]
def judge(t, e, s, cells, wall, **more):
    """t: times, e: mean kinetic energy, s: mean enstrophy |curl u|^2/2"""
    from scipy.interpolate import CubicSpline
    t, e, s = (np.asarray(q, float) for q in (t, e, s)); rt, re, rs = reference(); g = np.linspace(0, END, 2401); loss = lambda t, e: -CubicSpline(t, e)(g, 1); a, b = loss(t, e), loss(rt, re); sm, rm = CubicSpline(t, 2/RE*s)(g), CubicSpline(rt, 2/RE*rs)(g); i, j = a.argmax(), b.argmax()
    d = dict(peak=float(a[i]), peak_ref=float(b[j]), time=float(g[i]), time_ref=float(g[j]), energy_end=float(np.interp(END, t, e)), energy_end_ref=float(np.interp(END, rt, re)), swirl=float(sm.max()), swirl_ref=float(rm.max()), curve=float(np.sqrt(np.mean((a-b)**2))/b.max()), t=t.tolist(), e=e.tolist(), s=s.tolist(), cells=cells, wall=wall, **more); json.dump(d, open("swirl.json", "w")); print("RESULT", {k: v for k, v in d.items() if not isinstance(v, list)}, flush=True)
