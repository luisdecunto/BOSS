"""Ketchup in a Bostwick channel: a heap of a shear-thinning liquid spreads along a channel under its own weight. Shared by the tools: exact solution, steps in time, evaluation.
Stress = K x (shear rate)^n. Thin layer of height h: h_t = (h^(2+1/n) |h'|^(1/n-1) h')', in units where n/(2n+1) (density x g/K)^(1/n) = 1. Heap of volume 1 (per width).
Exact after a while, whatever the first shape was: edge = c t^(n/(2n+3)) and h^(n+2) = (n+2)/(n+1) a^n (c^(n+1) - s^(n+1)) t^(-a (n+2)), with a = n/(2n+3), s = x/t^a."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.special import beta
N = int(os.environ.get("N", 800)); LIQUIDS = {"syrup": 1., "yoghurt": .5, "ketchup": .25}; FILM, WIDE, EDGE = 1e-4, 6., 5.          # powers n; wet film in the channel; its length; the calculation ends when the edge is here
def exact(n): a = n/(2*n+3); k = ((n+2)/(n+1)*a**n)**(1/(n+2)); return a, (k*beta(1/(n+1), 1/(n+2)+1)/(n+1))**(-(n+2)/(2*n+3)), k
def profile(n, x, t): a, c, k = exact(n); return t**-a*k*np.clip(c**(n+1)-(x/t**a)**(n+1), 0, None)**(1/(n+2)), c*t**a
def spread(n, x, M, flux):
    """x: places of the unknowns, M: mass matrix, flux(h): vector and slope matrix. Backward Euler with steps that grow, each checked against two half steps, which are then combined (second order)"""
    a, c, _ = exact(n); end = (EDGE/c)**(1/a); h = np.maximum(FILM, np.clip((1.05-x)/.1, 0, 1)); t, dt, H = 0., 1e-6, [(0., h.copy())]
    def step(h0, d):
        u = h0.copy()
        for _ in range(12):
            f, K = flux(u); s = sl.spsolve((M/d+K).tocsc(), -(M@(u-h0)/d+f)); u = u+s
            if not np.isfinite(s).all() or np.abs(s).max() > 1: return None
            if np.abs(s).max() < 1e-10: return u
    while t < end:
        dt = min(dt, end*(1+1e-12)-t); A = step(h, dt); b = step(h, dt/2) if A is not None else None; b = step(b, dt/2) if b is not None else None
        if b is None: dt /= 3; continue
        e = np.abs(A-b).max()/max(b.max(), 1e-3)
        if e > 4e-3: dt *= max(.3, .8*(4e-3/e)**.5); continue
        h = 2*b-A; t += dt; H.append((t, h.copy())); dt *= min(1.6, .9*(4e-3/max(e, 1e-9))**.5)
    return H
def edge(x, h): i = np.where(h > 12*FILM)[0][-1]; return float(x[i]+(h[i]-12*FILM)/(h[i]-h[i+1])*(x[i+1]-x[i]))
def judge(runs, unknowns, wall):
    """runs: {liquid: (x sorted, [(t, h)])}"""
    out = {}
    for k, (x, H) in runs.items():
        n = LIQUIDS[k]; a, c, _ = exact(n); t = np.array([q[0] for q in H]); e = np.array([edge(x, q[1]) for q in H]); u = e > EDGE*.6; slope, zero = np.polyfit(t[u], e[u]**(1/a), 1); X, E = profile(n, x, t[-1]); d = float(np.sqrt(np.mean((H[-1][1]-X)[x < E]**2))/X.max()); power = float(np.polyfit(np.log(t[u]), np.log(e[u]), 1)[0]); q = max(1, len(t)//150); out[k] = dict(c=float(slope**a), c_exact=float(c), power=power, power_exact=a, shape=d, volume=float(np.trapezoid(H[-1][1], x)), t=t[::q].tolist(), edge=e[::q].tolist()); print("RESULT", k, {a: round(b, 5) for a, b in out[k].items() if a not in ("t", "edge")}, "steps", len(t), "end %.2g" % t[-1], flush=True)
    json.dump(dict(out, unknowns=unknowns, wall=wall), open("ketchup.json", "w")); np.savez_compressed("fields.npz", **{k+"_"+n: v for k, (x, H) in runs.items() for n, v in (("x", x), ("t", np.array([q[0] for q in H])), ("h", np.array([q[1] for q in H], "f4")))})
