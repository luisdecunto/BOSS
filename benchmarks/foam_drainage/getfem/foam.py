"""Draining foam in GetFEM. python foam.py N DT"""
import json, sys, time
import getfem as gf, numpy as np
from exact import *
n, dt0 = int(sys.argv[1]), float(sys.argv[2]); t0 = time.time(); its = 0; gf.util("trace level", 0)
def solve(L, start, left, right, tend, dt_, grow):
    """left(t), right(t): content at the ends, or None for no flow. Crank-Nicolson, or implicit Euler with growing steps on the way to rest."""
    global its
    m = gf.Mesh("cartesian", np.linspace(0, L, n+1)); f = m.outer_faces(); nr = m.normal_of_faces(f); m.set_region(1, f[:, nr[0] < 0]); m.set_region(2, f[:, nr[0] > 0]); W = gf.MeshFem(m, 1); W.set_classical_fem(2); mi = gf.MeshIm(m, 6); X = W.basic_dof_nodes()[0]; k = 1. if grow else .5
    md = gf.Model("real"); md.add_fem_variable("a", W); md.set_variable("a", start(X)); md.add_fem_data("b", W); md.add_initialized_data("dt", dt_); J = lambda q: f"(sqr({q})-sqrt(pos_part({q})+1e-10)/2*Grad_{q})"
    md.add_nonlinear_term(mi, f"(a-b)/dt*Test_a-({k}*{J('a')}+{1-k}*{J('b')})*Grad_Test_a"); ends = []
    for g, reg in ((left, 1), (right, 2)):
        if g: md.add_initialized_data(f"c{reg}", g(0.)); md.add_Dirichlet_condition_with_multipliers(mi, "a", W, reg, f"c{reg}"); ends.append((g, f"c{reg}"))
    t, i, h = 0., 0, dt_
    while t < tend-1e-9:
        h = min(h*grow if grow and i else h, tend-t); t += h; i += 1; md.set_variable("dt", h); md.set_variable("b", md.variable("a"))
        for g, name in ends: md.set_variable(name, g(t))
        k_, ok = md.solve("max_res", 1e-11, "max_iter", 60); assert ok, t; its += k_
    return X.copy(), md.variable("a").copy()
x1, a1 = solve(L1, lambda x: front(x, 0), lambda t: float(front(0., t)), None, TEND, dt0, 0); x2, a2 = solve(L2, lambda x: .1+.9*(x/L2)**8, None, lambda t: AC, 3e4, 1e-3, 1.25)
r = dict(n=n, dt=dt0, newton=int(its), wall=time.time()-t0, **errors(x1, a1, x2, a2)); json.dump(r, open(f"foam_{n}.json", "w")); print("RESULT", {k: v for k, v in r.items() if not isinstance(v, list)})
