"""Flow through a square duct, 1 x 1 x 2, fully developed at the end. Shared by the tools: exact solution, judging. Mean speed .01, viscosity 1e-3."""
import json
import numpy as np
NU, MEAN, LONG = 1e-3, .01, 2.
def exact(y, z, terms=60):                                   # speed / mean speed in a unit square
    k = np.arange(1, 2*terms, 2); s = 0*y; q = 0.
    for i in k: b = i*np.pi; s = s+(-1)**((i-1)//2)*(1-np.cosh(b*(z-.5))/np.cosh(b/2))*np.cos(b*(y-.5))/i**3; q += (1-2/b*np.tanh(b/2))/i**4
    return s*4/np.pi**3/(8/np.pi**4*q), 1/(8/np.pi**4*q)          # second: pressure gradient x side^2 / (viscosity x mean speed) = 28.45
def judge(name, y, z, u, drop, wall, unknowns):
    """y, z, u: speed / mean at points of one cross-section; drop: pressure gradient, same units as in exact"""
    e, g = exact(y, z); r = dict(speed_error=float(np.abs(u-e).mean()), drop=float(drop), drop_exact=float(g), y=y.tolist(), z=z.tolist(), u=u.tolist(), wall=wall, unknowns=int(unknowns)); json.dump(r, open(f"duct_{name}.json", "w")); print("RESULT", name, {k: v for k, v in r.items() if not isinstance(v, list)})
