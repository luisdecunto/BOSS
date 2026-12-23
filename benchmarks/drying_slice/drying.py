"""Water moving through a solid by diffusion, axisymmetric. Exact solutions of the two parts and the judging, shared by the tools.
slice  a round slice (radius 20 mm, 10 mm thick) dries at all sides. Exact: product of the series for a long cylinder and a wide plate (Newman 1936).
spot   a drop of water spreads in a dry solid that lets water pass in proportion to how wet it already is. Exact: a ball with a sharp edge (Pattle 1959)."""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros
RAD, HALF, D, HM = 20., 5., 3.6, 1.44                       # mm, mm, mm2/h (1e-9 m2/s), mm/h (4e-7 m/s): chosen, not measured
T_SLICE = np.r_[0, np.geomspace(1e-3, 24, 240)]             # h
C0, SIZE, T_SPOT = .1, 2.4, np.geomspace(1, 32, 241)        # the edge goes from 1 to 2
BP, BC = HM*HALF/D, HM*RAD/D
bp = np.array([brentq(lambda b: b*np.sin(b)-BP*np.cos(b), k*np.pi+1e-12, k*np.pi+np.pi/2) for k in range(80)])
z0 = np.r_[0, jn_zeros(1, 80)]; bc = np.array([brentq(lambda b: b*j1(b)-BC*j0(b), z0[k]+1e-12, z0[k+1]-1e-12) for k in range(80)])
plate = lambda z, t: sum(4*np.sin(b)/(2*b+np.sin(2*b))*np.cos(b*np.asarray(z)/HALF)*np.exp(-b*b*D*t/HALF**2) for b in bp)
rod = lambda r, t: sum(2*BC*j0(b*np.asarray(r)/RAD)/((b*b+BC*BC)*j0(b))*np.exp(-b*b*D*t/RAD**2) for b in bc)
water = lambda r, z, t: rod(r, t)*plate(z, t)               # 1 = as wet as at the start, 0 = in balance with the air
left = lambda t: sum(2*BP**2/(b*b*(b*b+BP*BP+BP))*np.exp(-b*b*D*t/HALF**2) for b in bp)*sum(4*BC**2/(b*b*(b*b+BC*BC))*np.exp(-b*b*D*t/RAD**2) for b in bc)
edge = lambda t: np.sqrt(10*C0)*t**.2
spot = lambda r, t: t**-.6*np.maximum(C0-np.asarray(r)**2*t**-.4/10, 0)


def measured_edge(s, u):                                    # u falls like a parabola up to the edge: straight line in s**2 through the outer half of the spot
    k = (u < .5*u.max()) & (u > .05*u.max()); a, b = np.polyfit(s[k]**2, u[k], 1); return float(np.sqrt(-b/a))
def judge(o, wall, unknowns):
    """o: slice = {t, left, centre, rim}, spot = {t, total, centre, edge, edge45}; rim = outer upper corner, edge45 = edge along the diagonal of the mesh"""
    a, b = o["slice"], o["spot"]; t = np.array(a["t"]); at = lambda q, s: float(np.interp(s, t, a[q])); T = [i for i in range(len(t)) if t[i] > .05]; r = dict(wall=wall, unknowns=unknowns)
    for h in (1, 8): r[f"left_{h}"], r[f"left_{h}_exact"] = float(np.exp(np.interp(h, t, np.log(a["left"])))), float(left(h))
    for q, x in (("centre", (0, 0)), ("rim", (RAD, HALF))): r[q+"_error"] = float(max(abs(a[q][i]-water(*x, t[i])) for i in T))
    s = np.array(b["t"]); r.update(edge=b["edge"][-1], edge_exact=float(edge(s[-1])), edge45=b["edge45"][-1], middle=b["centre"][-1], middle_exact=float(spot(0, s[-1])), lost=float(b["total"][-1]/b["total"][0]-1), edge_error=float(np.max(np.abs(np.array(b["edge"])/edge(s)-1))))
    print("RESULT", r); json.dump(dict(r, slice=a, spot=b), open("drying.json", "w"), default=float)
