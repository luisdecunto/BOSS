"""Draining foam in FEniCSx. python foam.py N DT"""
import json, sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from exact import *
n, dt0 = int(sys.argv[1]), float(sys.argv[2]); t0 = time.time(); frames, its = [], 0
def solve(L, start, left, right, tend, dt_, grow, keep):
    """left(t), right(t): content at the ends, or None for no flow. Crank-Nicolson, or implicit Euler with growing steps on the way to rest."""
    global its
    m = mesh.create_interval(MPI.COMM_WORLD, n, [0, L]); W = fem.functionspace(m, ("Lagrange", 2)); a, b, s = fem.Function(W), fem.Function(W), ufl.TestFunction(W); X = W.tabulate_dof_coordinates()[:, 0]; a.x.array[:] = start(X); b.x.array[:] = a.x.array; dt, k = fem.Constant(m, dt_), 1. if grow else .5
    DX = ufl.dx(metadata=dict(quadrature_degree=6)); root = lambda q: (q**2+1e-16)**.25; J = lambda q: q**2-root(q)/2*q.dx(0); F = (a-b)/dt*s*DX-(k*J(a)+(1-k)*J(b))*s.dx(0)*DX; ends = [(f, fem.Constant(m, f(0.)), x) for f, x in ((left, 0.), (right, L)) if f]
    bc = [fem.dirichletbc(c, fem.locate_dofs_geometrical(W, lambda p, x=x: np.isclose(p[0], x)), W) for _, c, x in ends]; P = NonlinearProblem(F, a, bcs=bc, petsc_options_prefix=f"f{int(grow)}_", petsc_options=dict(snes_rtol=1e-10, snes_atol=1e-11, snes_max_it=60, snes_linesearch_type="bt", ksp_type="preonly", pc_type="lu")); t, i = 0., 0
    while t < tend-1e-9:
        dt.value = min(float(dt.value)*grow if grow and i else float(dt.value), tend-t); t += float(dt.value); i += 1
        for f, c, _ in ends: c.value = f(t)
        P.solve(); assert P.solver.getConvergedReason() > 0, (t, P.solver.getConvergedReason()); its += P.solver.getIterationNumber(); b.x.array[:] = a.x.array
        if keep and i % keep == 0: o = np.argsort(X); frames.append((t, a.x.array[o].copy())); keep_x[:] = [X[o]]
    return X.copy(), a.x.array.copy()
keep_x = []; x1, a1 = solve(L1, lambda x: front(x, 0), lambda t: float(front(0., t)), None, TEND, dt0, 0, max(1, int(round(.1/dt0)))); x2, a2 = solve(L2, lambda x: .1+.9*(x/L2)**8, None, lambda t: AC, 3e4, 1e-3, 1.25, 0)
r = dict(n=n, dt=dt0, newton=its, wall=time.time()-t0, **errors(x1, a1, x2, a2)); json.dump(r, open(f"foam_{n}.json", "w")); np.savez_compressed("fields_foam.npz", x=keep_x[0], t=[f[0] for f in frames], a=[f[1] for f in frames]); print("RESULT", {k: v for k, v in r.items() if not isinstance(v, list)})
