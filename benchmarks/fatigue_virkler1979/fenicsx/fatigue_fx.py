"""FEniCSx: a new mesh for every crack length, fine at the tip. One quarter of the panel, quadratic squares, K from the energy released (integral over a ring around the tip). python fatigue_fx.py [CELLS]"""
import sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from fatigue import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 14; t0 = time.time(); keep = {}; size = [0]
def solve(a):
    m = mesh.create_unit_square(MPI.COMM_WORLD, 2*n, 2*n, mesh.CellType.quadrilateral); X = m.geometry.x; g = lambda L: np.r_[0, np.geomspace(.004*a*10/n, L, n)]; k = np.round(X*2*n).astype(int); lx = np.r_[a-g(a)[::-1], a+g(HALF-a)[1:]]; ly = np.r_[0, np.geomspace(.004*a*10/n, LONG, 2*n)]; X[:, 0], X[:, 1] = lx[k[:, 0]], ly[k[:, 1]]
    V = fem.functionspace(m, ("Lagrange", 2, (2,))); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); mu, la = E/2/(1+NU), E*NU/(1-NU**2); e = lambda w: ufl.sym(ufl.grad(w)); s = lambda w: la*ufl.tr(e(w))*ufl.Identity(2)+2*mu*e(w)
    def bc(i, w): Vi, _ = V.sub(i).collapse(); z = fem.Function(Vi); return fem.dirichletbc(z, fem.locate_dofs_geometrical((V.sub(i), Vi), w), V.sub(i))
    top = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[1], LONG)); ds = ufl.Measure("ds", m, subdomain_data=mesh.meshtags(m, 1, np.sort(top), np.ones(len(top), np.int32))); w = LinearProblem(ufl.inner(s(u), e(v))*ufl.dx, SMAX*v[1]*ds(1), bcs=[bc(0, lambda x: np.isclose(x[0], 0)), bc(1, lambda x: np.isclose(x[1], 0) & (x[0] > a-1e-9))], petsc_options_prefix="f", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}).solve()
    Q = fem.functionspace(m, ("Lagrange", 1)); q = fem.Function(Q); r1 = .8*min(a, HALF-a); r0 = .3*r1; q.interpolate(lambda x: np.clip((r1-np.hypot(x[0]-a, x[1]))/(r1-r0), 0, 1)); du = ufl.grad(w); G = 2*fem.assemble_scalar(fem.form((ufl.inner(ufl.dot(s(w), du[:, 0]), ufl.grad(q))-.5*ufl.inner(s(w), e(w))*q.dx(0))*ufl.dx)); size[0] = V.dofmap.index_map.size_global*2
    if any(abs(a-b) < .31 for b in np.linspace(A0, A1, 18)): P = V.tabulate_dof_coordinates()[:, :2]; S = fem.functionspace(m, ("Lagrange", 1)); vm = fem.Function(S); T = fem.functionspace(m, ("DG", 1)); z = fem.Function(T); z.interpolate(fem.Expression(s(w)[1, 1], T.element.interpolation_points)); keep[a] = (T.tabulate_dof_coordinates()[:, :2].copy(), z.x.array.copy(), P.copy(), w.x.array.reshape(-1, 2).copy())
    return np.sqrt(G*E)
r = grow(solve); A = sorted(keep); np.savez_compressed("fields_fatigue.npz", a=A, x=[keep[a][0] for a in A], s=np.array([keep[a][1] for a in A], "f4"), p=[keep[a][2] for a in A], u=np.array([keep[a][3] for a in A], "f4")); judge(r, time.time()-t0, size[0])
