"""A Slinky hangs from its top and is let go. It collapses from the top; the lower end hangs still in the air until the top arrives. Shared by the tools: the two springs of Cross and Wheatland (2012), the exact solution, the comparison. Units: g, mm, s (forces in microN).
Exact (Calkin 1993), if turns that touch stay together: the front is at the share s of the mass at the time t with s^2 (s1 - 2 s/3) = k t^2/m; the top has then fallen by (m g/k) s (s1 - s/2); all is over at t = (m s1^3/3k)^(1/2). s1: share of the mass whose turns are apart when it hangs."""
import json, os, time
import numpy as np
from scipy.optimize import brentq
G = 9810.; BEADS = int(os.environ.get("BEADS", 400)); SLINKY = {"metal": dict(m=215.5, l1=58., k=690., s1=.89, turns=86, length=1260., period=2.18), "plastic": dict(m=48.7, l1=66., k=220., s1=1., turns=39, length=1140., period=1.77)}          # mass, length with all turns touching, stiffness (g/s2), measured length when hanging and measured period. Each spring is cut into BEADS pieces, more than it has turns
class Spring:
    def __init__(s, name):
        s.__dict__.update(SLINKY[name]); s.n = BEADS; s.mb = s.m/s.n; s.gap = s.l1/s.n; s.kb = s.k*s.n; s.f1 = (1-s.s1)*s.m*G; s.r0 = s.gap-s.f1/s.kb; s.end = (s.m*s.s1**3/3/s.k)**.5          # bead mass, distance of touching beads, spring between two beads, pull with which touching turns hold together, length without force (negative), end of the collapse
        w = s.mb*G*np.arange(s.n-1, 0, -1); s.z = -np.r_[0, np.cumsum(np.maximum(s.gap, s.r0+w/s.kb))]          # hanging at rest: each spring carries what is below it
    def fallen(s, t): f = lambda q: q*q*(s.s1-2*q/3)-s.k*t*t/s.m; q = brentq(f, 0, s.s1); return s.m*G/s.k*q*(s.s1-q/2)
def judge(runs, wall):
    """runs: {name: (t, z(t, bead) falling, t, z of the lowest bead swinging)}"""
    d = dict(wall=wall, beads=BEADS); F = {}
    for k, (t, z, ts, zs) in runs.items():
        s = Spring(k); low = z[0, -1]-z[:, -1]; v = np.gradient(z.mean(1), t); half = s.end/2; got = float(z[0, 0]-np.interp(half, t, z[:, 0]))          # the distance between top and end, less the length when all turns touch, goes to zero: read from its last part
        near = (z[:, 0]-z[:, -1])-(s.gap*(s.n-1)); u = (near > .008*s.length) & (near < .06*s.length) & (np.arange(len(t)) < np.argmin(near)); p = np.poly1d(np.polyfit(t[u], near[u], 2)); end = float(min((a.real for a in p.roots if abs(a.imag) < 1e-9), key=lambda a: abs(a-t[u][-1]))); q = zs-zs.mean(); c = np.where((q[:-1] < 0) & (q[1:] >= 0))[0]; up = ts[c]-q[c]*(ts[c+1]-ts[c])/(q[c+1]-q[c]); d[k] = dict(hang=float(z[0, 0]-z[0, -1]), hang_measured=s.length, end=end, end_exact=s.end, half=got, half_exact=float(s.fallen(half)), low=float(np.interp(.95*s.end, t, low)/s.length), period=float(np.diff(up).mean()), period_measured=s.period, swings=len(up)-1, centre=float(np.polyfit(t[t < s.end]**2, (z[0].mean()-z.mean(1))[t < s.end], 1)[0]*2/G)); F.update({k+"_t": t[::4], k+"_z": z[::4].astype("f4"), k+"_ts": ts, k+"_zs": zs})
    json.dump(d, open("slinky.json", "w")); np.savez_compressed("fields.npz", **F); print("RESULT", {k: {a: round(b, 4) for a, b in d[k].items()} for k in runs}, round(wall, 1), "s", flush=True)
