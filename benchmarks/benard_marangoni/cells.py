"""A thin layer of liquid, heated from below, with a free surface. When does it start to form cells? Two causes: surface tension that falls with temperature (Marangoni number M) and warm liquid that rises (Rayleigh number R).
Small disturbance: 0 = -grad p + lap u + R T ez, div u = 0, 0 = lap T + w; bottom: no slip, T = 0; surface: w = 0, dT/dz = 0, du/dz = -M dT/dx. Lengths in layer depths. A box half a wave wide: pi/a.
Exact for R = 0: Pearson (1958). For R > 0: the same equations with sine waves along the layer, solved over the depth with Chebyshev polynomials (reference to 8 digits)."""
import json
import numpy as np
from scipy.linalg import eig
from scipy.optimize import minimize_scalar
SHARES = (0., 334.5, 669.)                                # R of the runs; at 669 no surface tension is needed any more
def pearson(a): return 8*a*a*np.cosh(a)*(a-np.sinh(a)*np.cosh(a))/(a**3*np.cosh(a)-np.sinh(a)**3)
def cheb(n): x = np.cos(np.pi*np.arange(n+1)/n); c = np.r_[2, np.ones(n-1), 2]*(-1.)**np.arange(n+1); X = np.tile(x, (n+1, 1)).T; D = np.outer(c, 1/c)/(X-X.T+np.eye(n+1)); return 2*(D-np.diag(D.sum(1))), (x+1)/2
def depth(a, R=None, M=None, n=24):
    """smallest M for a given R, or smallest R for a given M; w and T over the depth, waves with number a along the layer"""
    D, z = cheb(n); I, O = np.eye(n+1), np.zeros((n+1, n+1)); L = D@D-a*a*I; A = np.block([[L@L, -a*a*(R or 0)*I], [I, L]]); B = np.block([[O, O if R is not None else a*a*I], [O, O]]); N = n+1
    def row(i, w, t, bw=0, bt=0): A[i, :N], A[i, N:], B[i, :N], B[i, N:] = w, t, bw, bt
    o = 0*I[0]; row(0, I[0], o); row(n, I[n], o); row(n-1, D[n], o); row(N, o, D[0]); row(N+n, o, I[n])               # surface z = 1 is point 0, bottom is point n;   w'' = - a^2 M T at the surface
    row(1, (D@D)[0], a*a*(M or 0)*I[0], o, -a*a*I[0] if R is not None else o); v = eig(A, B, right=False); v = v[np.isfinite(v)&(abs(v) < 1e7)]; v = v[abs(v.imag) < 1e-6*abs(v)].real; return v[v > 1e-3].min()
def lowest(f, a0): r = minimize_scalar(f, bracket=(a0-.2, a0, a0+.2), tol=1e-9); return float(r.x), float(r.fun)
def critical(R): return lowest(lambda a: depth(a, R=R), 2.) if R < 660 else lowest(lambda a: depth(a, M=0), 2.1)
def store(rows, unknowns, wall):
    """rows: (R, a, M) of the runs around the lowest point; a parabola through three runs gives the lowest one"""
    out = {}
    for R in SHARES:
        q = [(a, m) for r, a, m in rows if r == R]; a, m = map(np.array, zip(*q)); c = np.polyfit(a, m, 2); ac = -c[1]/2/c[0]; ea, em = critical(R); out[f"{R:g}"] = dict(wave=float(ac), wave_exact=ea, critical=float(np.polyval(c, ac)), critical_exact=em, single_error=float(max(abs(mm/(depth(aa, R=R) if R < 660 else depth(aa, M=0))-1) for aa, mm in q)))
    out["unknowns"], out["wall"] = int(unknowns), wall; json.dump(out, open("cells.json", "w"), indent=1); [print("RESULT", k, v) for k, v in out.items()]
def waves(R): return [critical(R)[0]//.1*.1+d for d in (0., .05, .1)]
if __name__ == "__main__": print("Pearson formula and depth equations", pearson(1.993), depth(1.993, R=0)); [print("R", R, "wave number and lowest value", critical(R)) for R in SHARES]
