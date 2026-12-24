"""TEAM problem 13: a coil inside a frame of thin steel sheets, direct current of 1000 ampere-turns. Steel does not carry any amount of magnetism, it saturates. Shared by the tools: grid, coil, steel, comparison with the measurements.
The upper half is calculated (z > 0). Lengths in mm in the lists, m in the calculation. A thin sheet stands upright in the middle of the coil; two sheets bent like a C lead from it around the coil, one to the left (y -65 to -15), one to the right (y 15 to 65). Gaps of 0.5 mm separate them."""
import json, os, time
import numpy as np
from scipy.interpolate import PchipInterpolator
MU0 = 4e-7*np.pi; CURRENT = 1000.; FINE = [float(v) for v in os.environ.get("FINE", ".6,.6,.6").split(",")]          # finer cells along x, y, z
_H = [0, 16, 30, 54, 93, 143, 191, 210, 222, 233, 247, 258, 272, 289, 313, 342, 377, 433, 509, 648, 933, 1228, 1934, 2913, 4993, 7189, 9423]; _B = [0, .0025, .005, .0125, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8]          # magnetisation curve of the problem: A/m, T
_h = np.r_[_H, 9423+np.array([12820.3768-9423, 16544.7489-9423, 20716.3957-9423, 25550.0961-9423, 31520.6135-9423, 40320.4637-9423, 77303.8295-9423, 129272.791-9423, 2.26000019e6-9423])]; _b = np.r_[_B, 1.86530612, 1.93061224, 1.99591837, 2.06122449, 2.12653061, 2.19183673, 2.25714286, 2.32244898, 5.]
H_of_B, B_of_H = PchipInterpolator(_b, _h, extrapolate=True), PchipInterpolator(_h, _b, extrapolate=True); dH, dB = H_of_B.derivative(), B_of_H.derivative(); WB, WH = H_of_B.antiderivative(), B_of_H.antiderivative()
def lines(P, k):
    q = [P[0]]
    for a, b, n in zip(P, P[1:], [max(1, round((b-a)/s*FINE[k % len(FINE)])) for a, b, s in zip(P, P[1:], S(P))]): q += list(np.linspace(a, b, n+1)[1:])
    return np.array(q)*1e-3
def S(P): return [max(1., .1+.32*min(abs(abs((a+b)/2)-c) for c in P if abs(c) < 130)+abs(b-a)/3.2) for a, b in zip(P, P[1:])]
sym = lambda p: [-v for v in p[::-1] if v]+p
X = lines(sym([0, 1.6, 2.1, 5.3, 12, 25, 50, 75, 100, 113, 122.1, 125.3, 134, 160, 260]), 0); Y = lines(sym([0, 15, 25, 38, 55, 65, 75, 100, 130, 260]), 1); Z = lines([0, 10, 20, 30, 40, 50, 56, 60, 63.2, 70, 90, 140, 260], 2)
def steel(x, y, z):
    x, y, z = (np.asarray(q)*1e3 for q in (x, y, z)); s = np.where(y > 0, 1, -1); u, v = s*x, s*y; band = (v > 15) & (v < 65); return (z < 63.2) & ((np.abs(x) < 1.6) & (np.abs(y) < 25) | band & (u > 2.1) & (u < 125.3) & (z > 60) | band & (u > 122.1) & (u < 125.3))
def coil(x, y, z):                                           # upright vector whose curl is the current; winding 25 mm thick, corners of 25 mm inside
    d = np.hypot(np.clip(np.abs(x)-.05, 0, None), np.clip(np.abs(y)-.05, 0, None)); return CURRENT/.1*np.clip((.05-d)/.025, 0, 1)*(np.abs(z) < .05)
MEASURED = [1.33, 1.329, 1.286, 1.225, 1.129, .985, .655, .259, .453, .554, .637, .698, .755, .809, .901, .945, .954, .956, .960, .965, .970, .974, .981, .984, .985]          # T, mean over the section of the sheet
def sections():
    """for each of the 25 places: points on the section of the sheet, their weights, direction of the field"""
    g, w = np.polynomial.legendre.leggauss(3); cells = lambda a, b, L: (lambda e: (np.concatenate([(p+q)/2+(q-p)/2*g for p, q in zip(e, e[1:])]), np.concatenate([(q-p)/2*w for p, q in zip(e, e[1:])])))(np.array([a*1e-3, *[v for v in L if a*1e-3+1e-9 < v < b*1e-3-1e-9], b*1e-3])); out = []; e = 1e-6
    def add(a, b, c, k): P = [np.array([v]) if np.ndim(v) == 0 else v[0] for v in (a, b, c)]; W = [np.ones(1) if np.ndim(v) == 0 else v[1] for v in (a, b, c)]; G = np.stack(np.meshgrid(*P, indexing="ij"), -1).reshape(-1, 3); w_ = np.einsum("i,j,k->ijk", *W).ravel(); out.append((G, w_/w_.sum(), k))
    [add(cells(-1.6, 1.6, X), cells(-25, 25, Y), z*1e-3+(e if z == 0 else -e), 2) for z in (0, 10, 20, 30, 40, 50, 60)]; [add(x*1e-3+(e if x < 60 else -e), cells(15, 65, Y), cells(60, 63.2, Z), 0) for x in (2.1, 10, 20, 30, 40, 50, 60, 80, 100, 110, 122.1)]; [add(cells(122.1, 125.3, X), cells(15, 65, Y), z*1e-3+(e if z == 0 else -e), 2) for z in (60, 50, 40, 30, 20, 10, 0)]; return out
def judge(field, unknowns, wall):
    """field(points): B in T, all three parts"""
    Q = sections(); P = np.concatenate([q[0] for q in Q]); F = field(P); i = 0; b = []
    for G, w, k in Q: b.append(float(abs(w@F[i:i+len(G), k]))); i += len(G)
    m = np.array(MEASURED); b = np.array(b); e = b/m-1; d = dict(B=b.round(5).tolist(), measured=MEASURED, middle=float(np.abs(e[:7]).mean()), top=float(np.abs(e[7:18]).mean()), side=float(np.abs(e[18:]).mean()), worst=float(np.abs(e).max()), strongest=float(b[0]), unknowns=unknowns, wall=wall); json.dump(d, open("team13.json", "w")); print("RESULT", {k: v for k, v in d.items() if k != "measured"}, flush=True)
if __name__ == "__main__": print(len(X), len(Y), len(Z), (len(X)-1)*(len(Y)-1)*(len(Z)-1)); print((X*1e3).round(1)[len(X)//2:], (Y*1e3).round(1)[len(Y)//2:], (Z*1e3).round(1))
