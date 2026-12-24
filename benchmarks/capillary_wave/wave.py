"""A tiny wave between two liquids that swings by surface tension and fades by friction (benchmark of Lippert and others 2022). Shared by the tools: liquids, exact swing, evaluation. Box L x L, wave h = A cos(2 pi (x/L - 1/2)), no gravity, SI units.
Exact for small waves: h ~ exp(s t), s a root of the four conditions at the surface (both speeds and both stresses must fit). Runs of the tools are fitted with exp(-d t) cos(2 pi f t)."""
import json, os, time
import numpy as np
from scipy.optimize import least_squares
L, A, PERIODS = 2.6e-3, 5.5e-5, 5; K = 2*np.pi/L
PAIRS = dict(water_air=dict(lower=(998.2, 9.982e-4), upper=(1.19, 1.8207e-5), sigma=72.74e-3, paper=(11.46, 161.13)), novec_water=dict(lower=(1614., 1.24278e-3), upper=(998.2, 9.982e-4), sigma=49.5e-3, paper=(18.90, 79.53)))          # (density, viscosity); paper: damping and frequency per second, table 3
def exact(p, deep=True):
    """damping and frequency; deep: endless liquids, else a box of height L with walls that let the liquid slip"""
    (r1, m1), (r2, m2), g = p["lower"], p["upper"], p["sigma"]; H = L/2
    def det(s):                                              # vertical speed: a mix of exp(k y) and exp(q y) shapes in each liquid; y = 0 is the surface
        rows = np.zeros((4, 4), complex)
        for j, (r, m, sg) in enumerate(((r1, m1, 1), (r2, m2, -1))):
            q = np.sqrt(K*K+s*r/m+0j); q = q if q.real > 0 else -q
            for i, z in enumerate((K, q)):
                w, d1, d2, d3 = (1, sg*z, z*z, sg*z**3) if deep else (np.tanh(z*H), sg*z, z*z*np.tanh(z*H), sg*z**3); p_ = (m*(d3-K*K*d1)-r*s*d1)/K**2; rows[:, 2*j+i] = np.array([w, d1/K, m*(d2+K*K*w)/K/m1/K, (-p_+2*m*d1)/m1/K])*sg          # speed up, speed along, shear, push on the surface
        e = g*K*K/s/m1/K; rows[3, 0:2] += e*(np.array([1, 1]) if deep else np.tanh(np.array([K, np.sqrt(K*K+s*r1/m1+0j)])*H)); n = np.abs(rows).max(0); return np.linalg.det(rows/n)
    s = complex(-2*m1/r1*K*K, np.sqrt(g*K**3/(r1+r2)))
    for _ in range(60): h = 1e-5*abs(s); f = det(s); d = (det(s+h)-det(s-h))/2/h; s -= f/d; 
    return float(-s.real), float(s.imag/2/np.pi)
def fit(t, h, p):
    """damping and frequency of h(t)/A after the first quarter swing"""
    d, f = p["paper"]; u = t > .25/f; g = lambda q: np.exp(-q[0]*t[u])*(q[1]*np.cos(2*np.pi*q[2]*t[u])+q[3]*np.sin(2*np.pi*q[2]*t[u]))+q[4]-h[u]; r = least_squares(g, [d, 1, f, 0, 0], x_scale=[d, 1, f/50, .1, .01]); return float(r.x[0]), float(r.x[2])
def column(eta, n):
    """share of the lower liquid in every cell of an n x n grid, for heights eta at 8 places per column; rows from the bottom"""
    dy = L/n; e = eta.reshape(n, 8); return np.array([np.clip((e-j*dy)/dy, 0, 1).mean(1) for j in range(n)])
def start(n): x = (np.arange(8*n)+.5)/(8*n); return column(L/2+A*np.cos(2*np.pi*(x-.5)), n)
def judge(runs, size, wall):
    """runs: {pair: (t, h/A in the middle)}"""
    out = {}
    for k, (t, h) in runs.items(): p = PAIRS[k]; d, f = fit(np.asarray(t), np.asarray(h), p); e = exact(p, False); q = slice(None, None, max(1, len(t)//400)); out[k] = dict(damping=d, frequency=f, damping_paper=p["paper"][0], frequency_paper=p["paper"][1], damping_exact=e[0], frequency_exact=e[1], t=np.asarray(t)[q].tolist(), h=np.round(np.asarray(h)[q], 5).tolist()); print("RESULT", k, {a: round(b, 3) for a, b in out[k].items() if a not in "th"}, flush=True)
    json.dump(dict(out, wall=wall, **size), open("wave.json", "w"))
if __name__ == "__main__":
    for k, p in PAIRS.items(): print(k, "deep", exact(p), "box", exact(p, False), "paper", p["paper"])
