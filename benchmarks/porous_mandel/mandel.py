"""Mandel's problem: a wet porous block between two smooth stiff plates is squeezed by a constant force, the liquid leaves at the two open sides. Exact series. One quarter: 1 x 1, plate on top.
Shear modulus 1, Poisson 0.2, liquid and grains incompressible, permeability / viscosity such that the diffusion constant is 1, force 1 on the quarter."""
import numpy as np
G, NU = 1., .2; E = 2*G*(1+NU); LA = 2*G*NU/(1-2*NU); KAPPA = 1/(LA+2*G); FORCE = 1.
def _roots(n=400):                                          # tan x = (1-nu)/(nu_u-nu) x with nu_u = 1/2
    k = (1-NU)/(.5-NU); r = []
    for i in range(n):
        lo, hi = i*np.pi+1e-10, (i+.5)*np.pi-1e-13
        for _ in range(100): m = (lo+hi)/2; lo, hi = (m, hi) if np.tan(m) < k*m else (lo, m)
        r.append((lo+hi)/2)
    return np.array(r)
R = _roots(); Q = R-np.sin(R)*np.cos(R)
def pressure(x, t): x = np.asarray(x, float); return FORCE*np.tensordot(np.sin(R)/Q*np.exp(-R*R*t), np.cos(np.multiply.outer(R, x))-np.cos(R).reshape((-1,)+(1,)*x.ndim), 1)
def plate(t): return -FORCE*(1-NU)/2/G+FORCE*.5/G*(np.sin(R)*np.cos(R)/Q*np.exp(-R*R*t)).sum()          # movement of the plate
TIMES = np.r_[0, np.geomspace(1e-4, 1., 121)]; SHOW = (1e-2, 5e-2, .1, .3, 1.)
def evaluate(t, mid, plate_, prof):                         # t: times, mid: pressure in the middle, plate_: movement; prof: time -> (x, p)
    t, mid, plate_ = map(np.asarray, (t, mid, plate_)); ex = np.array([pressure(0., s) for s in t]); w = t > 5e-3; r = dict(peak=float(mid[w].max()), peak_exact=float(max(pressure(0., s) for s in np.linspace(.01, .2, 400))), middle_error=float(np.abs(mid-ex)[w].max()/ex.max()), plate_error=float(np.abs(plate_[w]/np.array([plate(s) for s in t[w]])-1).max()), t=t.tolist(), mid=mid.tolist(), plate=plate_.tolist())
    r["profile_error"] = float(max(np.abs(p-pressure(x, s)).max() for s, (x, p) in prof.items())/ex.max()); r["profiles"] = {f"{s:g}": [np.asarray(x).tolist(), np.asarray(p).tolist()] for s, (x, p) in prof.items()}; return r
def steps(n=1): t = np.unique(np.r_[TIMES, SHOW]); return np.unique(np.concatenate([np.linspace(a, b, n+1) for a, b in zip(t[:-1], t[1:])]))
