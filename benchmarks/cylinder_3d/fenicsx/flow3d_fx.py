"""FEniCSx: steady flow, quadratic bricks with curved sides, pressure of degree 1, Newton with a direct solver. Forces from the equations at the nodes of the cylinder. python flow3d_fx.py [N]"""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from flow3d import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; t0 = time.time(); nz = max(3, n); key, X, cells = {}, [], []
def node(x): k = tuple(np.round(x, 8)); return key.setdefault(k, len(key)) if k in key or not X.append(x) else 0
z = H/2*(1-grade(nz, 3.)[::-1])[::1]; z = H/2*grade(nz, 3.)          # finer at the wall z = 0; symmetry plane at z = H/2
for f, ms, mt, g in blocks(n):
    s, t = grade(ms, g), np.linspace(0, 1, mt+1)
    for i in range(ms):
        for j in range(mt):
            for k in range(nz):
                P = {}
                for c in (0, .5, 1):
                    for b in (0, .5, 1):
                        for a in (0, .5, 1): p = f(s[i]+a*(s[i+1]-s[i]), t[j]+b*(t[j+1]-t[j])); P[a, b, c] = node([p[0], p[1], z[k]+c*(z[k+1]-z[k])])
                V = [(a, b, c) for c in (0, 1) for b in (0, 1) for a in (0, 1)]; Ed = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]; Fc = [(0, 1, 2, 3), (0, 1, 4, 5), (0, 2, 4, 6), (1, 3, 5, 7), (2, 3, 6, 7), (4, 5, 6, 7)]; mid = lambda q: tuple(np.mean([V[e] for e in q], 0)); cells.append([P[v] for v in V]+[P[mid(e)] for e in Ed]+[P[mid(e)] for e in Fc]+[P[.5, .5, .5]])
m = mesh.create_mesh(MPI.COMM_WORLD, np.array(cells), basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)), np.array(X)); print("cells", len(cells), flush=True)
EL = basix.ufl.element; W = fem.functionspace(m, basix.ufl.mixed_element([EL("Lagrange", "hexahedron", 2, shape=(3,)), EL("Lagrange", "hexahedron", 1)])); V, vm = W.sub(0).collapse(); Vz, _ = W.sub(0).sub(2).collapse(); w = fem.Function(W); u, p = ufl.split(w); v, q = ufl.TestFunctions(W); dx = ufl.dx(metadata={"quadrature_degree": 5}); g = ufl.grad
F = (NU*ufl.inner(g(u), g(v))+ufl.inner(ufl.dot(g(u), u), v)-p*ufl.div(v)-q*ufl.div(u))*dx; cyl = lambda x: np.hypot(x[0]-XC, x[1]-YC) < RAD+1e-6; wall = lambda x: np.isclose(x[1], 0) | np.isclose(x[1], H) | np.isclose(x[2], 0) | cyl(x)
ui, u0, uz = fem.Function(V), fem.Function(V), fem.Function(Vz); ui.interpolate(lambda x: np.vstack([inflow(x[1], x[2]), 0*x[0], 0*x[0]])); L = lambda where: fem.locate_dofs_geometrical((W.sub(0), V), where); bcs = [fem.dirichletbc(ui, L(lambda x: np.isclose(x[0], 0)), W.sub(0)), fem.dirichletbc(u0, L(wall), W.sub(0)), fem.dirichletbc(uz, fem.locate_dofs_geometrical((W.sub(0).sub(2), Vz), lambda x: np.isclose(x[2], H/2)), W.sub(0).sub(2))]
N = W.dofmap.index_map.size_global; print("unknowns", N, flush=True); pr = NonlinearProblem(F, w, bcs=bcs, petsc_options_prefix="f", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-9, "snes_atol": 1e-10, "snes_monitor": None}); pr.solve(); assert pr.solver.getConvergedReason() > 0
c = []
for i in (0, 1): e = fem.Function(V); e.x.array.reshape(-1, 3)[fem.locate_dofs_geometrical(V, cyl), i] = 1; c.append(-2*SCALE*fem.assemble_scalar(fem.form((NU*ufl.inner(g(u), g(e))+ufl.inner(ufl.dot(g(u), u), e)-p*ufl.div(e))*dx)))
judge(n, c[0], c[1], time.time()-t0, N, cells=len(cells)); Uh = w.sub(0).collapse(); np.savez_compressed("fields_flow3d.npz", x=V.tabulate_dof_coordinates().astype("f4"), u=Uh.x.array.reshape(-1, 3).astype("f4"))
