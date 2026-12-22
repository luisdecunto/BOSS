"""Sloshing: water height at the left wall against linear wave theory for two fluids (water 0.5 m, air 0.3 m, slip walls)."""
import json, os, re, sys
import numpy as np
from scipy.optimize import curve_fit
for n in [int(a) for a in sys.argv[1:]] or (50, 100):
    d = f"slosh{n}"; ny = int(.8*n); ts = sorted((float(a), a) for a in os.listdir(d) if re.fullmatch(r"[\d.]+", a)); t, h, vol = [], [], []
    for a, s in ts:
        x = open(f"{d}/{s}/alpha.water").read(); m = re.search(r"List<scalar>\s*\d+\s*\(([^)]*)\)", x); v = np.array(m[1].split(), float).reshape(ny, n); t.append(a); H = v.sum(0)*.8/ny; h.append(H[0]); vol.append(H.mean())
    t, h = np.array(t), np.array(h); k, g, rw, ra = np.pi, 9.81, 1000., 1.; w = np.sqrt((rw-ra)*g*k/(rw/np.tanh(k*.5)+ra/np.tanh(k*.3))); f = lambda t, a, w, z, p, c: a*np.exp(-z*t)*np.cos(w*t+p)+c; q, _ = curve_fit(f, t, h, [.02, w, .01, 0, .5]); r = dict(cells=n*ny, period=2*np.pi/q[1], period_theory=2*np.pi/w, error=w/q[1]-1, amplitude=q[0], damping_per_s=q[2], volume_change=vol[-1]/vol[0]-1, t=t.tolist(), h=h.tolist()); json.dump(r, open(f"slosh{n}.json", "w")); print("RESULT", {k: v for k, v in r.items() if k not in "th"})
