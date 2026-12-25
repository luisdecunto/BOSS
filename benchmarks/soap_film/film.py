"""Soap films. 1: between two equal rings that are pulled apart. 2: in a frame of four edges of a tetrahedron. Shared by the tools: exact answers, measurement, comparison.
Rings: radius 1, distance h. The film is r(angle, s), s = 0 at the neck and 1 at the ring; an eighth of it is enough. The neck a is prescribed and the distance follows, so the film can also be calculated where it would burst."""
import csv, json, os, time
import numpy as np
from scipy.optimize import brentq
NECKS = np.r_[.995, np.arange(.98, .099, -.02)]; U = brentq(lambda u: u*np.tanh(u)-1, 1, 2); H_EXACT, A_EXACT = 2*U/np.cosh(U), 1/np.cosh(U); FRAME = lambda x, y: x+y-2*x*y          # height of the frame: (0,0,0), (1,0,1), (1,1,0), (0,1,1)
distance = lambda a: 2*a*np.arccosh(1/a)          # exact: a catenoid
def frame_area():
    from scipy.special import ellipk
    return ellipk(3/4)/ellipk(1/4)          # exact: a piece of Schwarz's D surface, K(sqrt(3)/2)/K(1/2) = 1.279262
def measured(): return np.array([[float(v) for v in l] for l in csv.reader(q for q in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "ito2010.csv")) if q[0] not in "#d")])
def judge(h, force, area, frame, unknowns, wall, **more):
    """for all NECKS: distance of the rings, pull on a ring / tension, area; area of the film in the frame"""
    from scipy.interpolate import CubicSpline
    a, h, force, area = NECKS[::-1], *(np.asarray(q, float)[::-1] for q in (h, force, area)); g = np.linspace(a[0], a[-1], 20001); H, F, S = (CubicSpline(a, q)(g) for q in (h, force, area)); i = H.argmax(); M = measured(); M = M[M[:, 2] == 1]; M = M[M[:, 0] > .1]; up = slice(i, None); neck = lambda d: float(np.interp(d, H[up][::-1], g[up][::-1])); two = float(np.interp(2*np.pi, S[up][::-1], H[up][::-1]))
    d = dict(burst=float(H[i]), burst_exact=H_EXACT, neck=float(g[i]), neck_exact=A_EXACT, neck1=neck(1.), neck1_exact=brentq(lambda q: distance(q)-1, A_EXACT, .999), force1=float(np.interp(1., H[up][::-1], F[up][::-1])), equal=two, equal_exact=brentq(lambda d: (lambda q: 2*np.pi*q*q*(np.arccosh(1/q)+np.sinh(2*np.arccosh(1/q))/2))(brentq(lambda q: distance(q)-d, A_EXACT, .9999))-2*np.pi, .5, 1.3), measured=float(max(abs(neck(d)/m-1) for d, m, _ in M)), measured_burst=float(M[:, 0].max()), frame=frame, frame_exact=float(frame_area()), curve=dict(a=a.tolist(), h=h.tolist(), area=area.tolist()), unknowns=unknowns, wall=wall, **more)
    d["force1_exact"] = 2*np.pi*d["neck1_exact"]; json.dump(d, open("film.json", "w")); print("RESULT", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items() if k != "curve"}, flush=True)
