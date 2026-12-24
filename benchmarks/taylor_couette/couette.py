"""Liquid between two upright cylinders. The inner one turns. Above a certain speed the flow breaks up into rings that lie on each other like doughnuts (Taylor 1923). Shared by the tools: exact critical speed, comparison.
Lengths in gap widths, speeds in the speed of the inner wall. Re = speed x gap / viscosity. RATIO = inner radius / outer radius."""
import json, os, time
import numpy as np
from scipy.optimize import minimize_scalar
RATIO = .5; R1, R2 = RATIO/(1-RATIO), 1/(1-RATIO); A = -R1/(R2**2-R1**2); B = R1*R2**2/(R2**2-R1**2); V = lambda r: A*r+B/r          # flow without rings
def cheb(n):
    x = np.cos(np.pi*np.arange(n+1)/n); c = np.r_[2, np.ones(n-1), 2]*(-1)**np.arange(n+1); X = np.tile(x, (n+1, 1)).T; D = np.outer(c, 1/c)/(X-X.T+np.eye(n+1)); return D-np.diag(D.sum(1)), x
def critical(k, n=40):
    """lowest speed at which rings of the wave number k can live: L (L-k2) u = 2 k2 Re2 V/r v, (L-k2) v = 2 A u, L = d/dr (d/dr+1/r), Chebyshev points"""
    D, x = cheb(n); r = R1+(1-x)/2; D = -2*D; L = D@(D+np.diag(1/r)); M = L-k*k*np.eye(n+1); Z = np.zeros((n+1, n+1)); P = np.block([[M@M, Z], [-2*A*np.eye(n+1), M]]); Q = np.block([[Z, np.diag(2*k*k*V(r)/r)], [Z, Z]])
    for row, w in ((0, np.r_[np.eye(n+1)[0], np.zeros(n+1)]), (n, np.r_[np.eye(n+1)[n], np.zeros(n+1)]), (1, np.r_[D[0], np.zeros(n+1)]), (n-1, np.r_[D[n], np.zeros(n+1)]), (n+1, np.r_[np.zeros(n+1), np.eye(n+1)[0]]), (2*n+1, np.r_[np.zeros(n+1), np.eye(n+1)[n]])): P[row] = w; Q[row] = 0
    m = np.linalg.eigvals(np.linalg.solve(P, Q)); m = m[abs(m.imag) < 1e-8*abs(m).max()].real; return float(1/np.sqrt(np.abs(m).max()))
def exact(): q = minimize_scalar(critical, bracket=(2.9, 3.1, 3.4), tol=1e-10); return float(q.fun), float(q.x)
def lowest(f):
    """smallest value of f and its place, from a curve of fourth degree through five wave numbers"""
    k = np.array([2.6, 2.9, 3.2, 3.5, 3.8]); y = np.array([f(q) for q in k]); p = np.poly1d(np.polyfit(k-3.2, y, 4)); z = [q.real for q in p.deriv().roots if abs(q.imag) < 1e-9 and abs(q.real) < .6]; z = min(z, key=p); return float(p(z)), float(z+3.2), dict(k=k.tolist(), Re=y.tolist())
FAST = 100.                                                  # a speed well above the critical one, for the full flow with rings of the critical size
def onset(T, first, steps=60):
    """critical Re from the operator v -> T(v): v = Re2 T(v). Power iteration"""
    v = first/np.linalg.norm(first); m = 0
    for i in range(steps): w = T(v); n = float(v@w); v = w/np.linalg.norm(w)*np.sign(n); done = abs(n-m) < 1e-12*abs(n); m = n; _ = done
    return 1/np.sqrt(abs(m)), v
def judge(d, wall):
    c, k = exact(); d.update(critical_exact=c, wave_exact=k, wall=wall); json.dump(d, open("couette.json", "w")); print("RESULT", {k: v for k, v in d.items() if not isinstance(v, (dict, list))}, flush=True)
if __name__ == "__main__":
    for RATIO in (.5, .7, .8, .9, .95): R1, R2 = RATIO/(1-RATIO), 1/(1-RATIO); A = -R1/(R2**2-R1**2); B = R1*R2**2/(R2**2-R1**2); print(RATIO, exact())
