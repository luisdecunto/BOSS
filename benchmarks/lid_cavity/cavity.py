"""Square box whose lid slides with speed 1. Reynolds number = side x speed / viscosity. Shared by the tools: published numbers and comparison."""
import csv, glob, json, os, sys, time
import numpy as np
from scipy.interpolate import RectBivariateSpline, CubicSpline
from scipy.optimize import minimize
PSI = {1000: -.118942, 2500: -.121470, 5000: -.122233, 7500: -.122386, 10000: -.122390, 12500: -.122326, 15000: -.122245, 17500: -.122167, 20000: -.122084}          # Erturk and others 2005, tables 1, 2 and 4: strength of the big vortex, continued to an endlessly fine grid
CORNER = {1000: .0017281, 5000: .0030604, 10000: .0031758, 20000: .0027967}; CENTRE = {1000: (.53, .565), 5000: (.515, .535), 10000: (.5117, .53), 20000: (.51, .5267)}          # table 5: vortex in the lower right corner; centre of the big one
def table(Re):
    r = list(csv.reader(l for l in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "erturk2005.csv")) if l[0] != "#")); j = r[0].index(f"Re{Re}"); return {k: np.array([[float(q[1]), float(q[j])] for q in r[1:] if q[0] == k]) for k in "uv"}
def grade(n, f): t = np.linspace(-1, 1, n+1); return (1+np.tanh(f*t)/np.tanh(f))/2          # finer at the walls
def judge(Re, x, y, psi, xu, u, yv, v, wall, cells, **more):
    """x, y, psi[i, j]: stream function; u at heights xu on the vertical middle line; v at places yv on the horizontal one"""
    S = RectBivariateSpline(x, y, psi); i, j = np.unravel_index(psi.argmin(), psi.shape); m = minimize(lambda q: 1e2*S(*q)[0, 0], [x[i], y[j]], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12)); g = np.linspace(.55, .999, 300); h = np.linspace(.001, .4, 300); T = table(Re); U, V = CubicSpline(xu, u)(T["u"][:, 0]), CubicSpline(yv, v)(T["v"][:, 0])
    r = dict(Re=Re, psi=float(m.fun/1e2), psi_ref=PSI[Re], x=float(m.x[0]), y=float(m.x[1]), centre_off=float(np.hypot(m.x[0]-CENTRE[Re][0], m.x[1]-CENTRE[Re][1])), corner=float(S(g, h).max()), corner_ref=CORNER[Re], profile=float(max(abs(U-T["u"][:, 1]).max(), abs(V-T["v"][:, 1]).max())), xu=np.asarray(xu).tolist(), u=np.asarray(u).tolist(), yv=np.asarray(yv).tolist(), v=np.asarray(v).tolist(), wall=wall, cells=cells, **more); f = "cavity.json"; d = json.load(open(f)) if os.path.exists(f) else {}; d[str(Re)] = r; json.dump(d, open(f, "w")); print("RESULT", {k: q for k, q in r.items() if not isinstance(q, list)}, flush=True)
