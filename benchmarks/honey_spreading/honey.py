"""Honey that spreads under its own weight (Huppert 1982). Shared by the tools: exact solution, steps in time, evaluation.
Thin layer of height h: h_t = div(h^3 grad h), in units where g/(3 viscosity) = 1. line: a long strip of honey (volume 1 per length on each side of its middle), round: a blob on a plate (volume 1).
Exact after a while, whatever the first shape was: edge = c (V^3 t)^(1/5) for the strip and c (V^3 t)^(1/8) for the blob, with c = 1.411 and 0.894."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.special import gamma
N = int(os.environ.get("N", 800)); POWER = dict(line=5, round=8); FILM = 1e-4; END = dict(line=3000., round=30000.); WIDE = dict(line=8.5, round=4.)          # cells; the plate is wet with a film this thick; end of the calculation; size of the plate
C = dict(line=((1/5)*(3/10)**(1/3)*np.pi**.5*gamma(1/3)/gamma(5/6))**(-3/5), round=(2**10/(3**4*np.pi**3))**(1/8))
def profile(kind, x, t):                                     # exact height
    p, k, d = POWER[kind], C[kind], dict(line=1/5, round=1/4)[kind]; e = k*t**(1/p); top = dict(line=(3/10)**(1/3)*k**(2/3), round=(3/16)**(1/3)*k**(2/3))[kind]*t**-d; return top*np.clip(1-(x/e)**2, 0, None)**(1/3), e
def first(kind, x): a = dict(line=1., round=np.pi**-.5)[kind]; return np.maximum(FILM, np.where(x < a, 1., 0.))          # a column with straight sides, height 1; for the strip x counts from its middle
def spread(kind, x, M, flux, free=None):
    """x: places of the unknowns, M: mass matrix, flux(h): vector and slope matrix of int h^3 h' v'. Backward Euler with steps that grow, each checked against two half steps, which are then combined (second order)"""
    h = first(kind, x); t, dt, H = 0., 1e-5, [(0., h.copy())]
    def step(h0, d):
        u = h0.copy()
        for _ in range(12):
            f, K = flux(u); s = sl.spsolve((M/d+K).tocsc(), -(M@(u-h0)/d+f)); u = u+s
            if np.abs(s).max() < 1e-10: return u
        return None
    while t < END[kind]:
        dt = min(dt, END[kind]-t+1e-12); a = step(h, dt); b = step(h, dt/2) if a is not None else None; b = step(b, dt/2) if b is not None else None
        if b is None: dt /= 3; continue
        e = np.abs(a-b).max()/max(b.max(), 1e-3)
        if e > 4e-3: dt *= max(.3, .8*(4e-3/e)**.5); continue
        h = 2*b-a; t += dt; H.append((t, h.copy())); dt *= min(1.6, .9*(4e-3/max(e, 1e-9))**.5)
    return H
def edge(x, h): i = np.where(h > 12*FILM)[0][-1]; return float(x[i]+(h[i]-12*FILM)/(h[i]-h[i+1])*(x[i+1]-x[i]))
def judge(runs, unknowns, wall):
    """runs: {kind: (x sorted, [(t, h)])}"""
    out = {}
    for k, (x, H) in runs.items():
        t = np.array([q[0] for q in H]); e = np.array([edge(x, q[1]) for q in H]); u = t > t[-1]/100; p = POWER[k]; a, b = np.polyfit(t[u], e[u]**p, 1); vol = np.trapezoid(H[-1][1]*(1 if k == "line" else 2*np.pi*x), x); X, E = profile(k, x, t[-1]); d = float(np.sqrt(np.mean((H[-1][1]-X)[x < E]**2))/X.max()); power = float(np.polyfit(np.log(t[u]), np.log(e[u]), 1)[0]); q = max(1, len(t)//150); out[k] = dict(c=float(a**(1/p)), c_exact=float(C[k]), power=power, power_exact=1/p, shape=d, volume=float(vol), t=t[::q].tolist(), edge=e[::q].tolist()); print("RESULT", k, {a: round(b, 5) for a, b in out[k].items() if a not in ("t", "edge")}, "steps", len(t), flush=True)
    json.dump(dict(out, unknowns=unknowns, wall=wall), open("honey.json", "w")); np.savez_compressed("fields.npz", **{k+"_"+n: v for k, (x, H) in runs.items() for n, v in (("x", x), ("t", np.array([q[0] for q in H])), ("h", np.array([q[1] for q in H], "f4")))})
