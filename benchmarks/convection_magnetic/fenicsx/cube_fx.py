"""FEniCSx: the same cube with brick elements. Speed quadratic, pressure linear; temperature and electric potential quadratic. Steps in time (second order), convection and magnetic force taken from the last two steps, so that all matrices stay the same, until nothing changes.
mpirun -n 4 python cube_fx.py DIRECTION CELLS TIME_STEP END"""
import json, sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from cube import *
f, n, dt, end = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); C = MPI.COMM_WORLD; t0 = time.time(); m = mesh.create_unit_cube(C, n, n, n, mesh.CellType.hexahedron, ghost_mode=mesh.GhostMode.none); x = m.geometry.x; k = 2.2; x[:] = .5+.5*np.tanh(k*(2*x-1))/np.tanh(k)
Q2, V2, Q1 = fem.functionspace(m, ("Lagrange", 2)), fem.functionspace(m, ("Lagrange", 2, (3,))), fem.functionspace(m, ("Lagrange", 1)); dx = ufl.Measure("dx", m, metadata=dict(quadrature_degree=4)); b, ez = ufl.as_vector([float(a) for a in FIELDS[f]]), ufl.as_vector((0., 0., 1.)); K = fem.Constant(m, PETSc.ScalarType(1.5/dt)); g = ufl.grad; d = ufl.dot
u, u1, u2, us, T, T1, T2, p, q, E = [fem.Function(V2) for _ in range(4)]+[fem.Function(Q2) for _ in range(3)]+[fem.Function(Q1) for _ in range(2)]+[fem.Function(Q2)]; T1.interpolate(lambda x: 0*x[0]+.5); T.x.array[:] = T1.x.array; T2.x.array[:] = T1.x.array
m.topology.create_connectivity(2, 3); F = mesh.exterior_facet_indices(m.topology); at = lambda V, s: fem.locate_dofs_geometrical(V, s); wall = fem.dirichletbc(np.zeros(3), fem.locate_dofs_topological(V2, 2, F), V2); hot = [fem.dirichletbc(1., at(Q2, lambda x: np.isclose(x[0], 0)), Q2), fem.dirichletbc(0., at(Q2, lambda x: np.isclose(x[0], 1)), Q2)]
w, v, s, r, a, c = ufl.TrialFunction(V2), ufl.TestFunction(V2), ufl.TrialFunction(Q2), ufl.TestFunction(Q2), ufl.TrialFunction(Q1), ufl.TestFunction(Q1); ue, Te = 2*u1-u2, 2*T1-T2; h = (4*T1-T2)/3; hu = (4*u1-u2)/3
conv = d(ue, ufl.nabla_grad(ue)); J = HA*ufl.cross(ue, b)-g(E)
P = {"flow": (K*d(w, v)*dx+NU*ufl.inner(g(w), g(v))*dx, K*d(hu, v)*dx-d(conv, v)*dx-d(g(p), v)*dx+d(T*ez+HA*NU*ufl.cross(J, b), v)*dx, [wall], us, "cg", "jacobi"),
     "heat": (K*s*r*dx+KAPPA*d(g(s), g(r))*dx, K*h*r*dx-d(ue, g(Te))*r*dx, hot, T, "cg", "jacobi"),
     "current": (d(g(s), g(r))*dx, HA*d(ufl.cross(ue, b), g(r))*dx, [], E, "cg", "hypre"), "pressure": (d(g(a), g(c))*dx, -K*ufl.div(us)*c*dx, [], q, "cg", "hypre"), "repair": (d(w, v)*dx, d(us, v)*dx-1/K*d(g(q), v)*dx, [wall], u, "cg", "jacobi")}
class Solve:
    def __init__(self, name, a, L, bc, x, kind, pc):
        self.a, self.L, self.bc, self.x = fem.form(a), fem.form(L), bc, x; self.A = petsc.create_matrix(self.a); self.b = petsc.create_vector(x.function_space); self.k = PETSc.KSP().create(C); self.k.setOperators(self.A); self.k.setType(kind); self.k.getPC().setType(pc); self.k.setTolerances(rtol=1e-6 if name != "current" else 1e-7, atol=1e-12); self.k.setInitialGuessNonzero(True); self.null = not bc
        petsc.assemble_matrix(self.A, self.a, bcs=self.bc); self.A.assemble()
        if self.null: N = PETSc.NullSpace().create(constant=True, comm=C); self.A.setNullSpace(N); self.N = N
    def __call__(self):
        with self.b.localForm() as l: l.set(0)
        petsc.assemble_vector(self.b, self.L); petsc.apply_lifting(self.b, [self.a], [self.bc]); self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE); petsc.set_bc(self.b, self.bc)
        if self.null: self.N.remove(self.b)
        self.k.solve(self.b, self.x.x.petsc_vec); self.x.x.scatter_forward(); assert self.k.getConvergedReason() > 0, self.k.getConvergedReason()
S = {k_: Solve(k_, *v_) for k_, v_ in P.items()}; total = lambda e: C.allreduce(fem.assemble_scalar(e), op=MPI.SUM)
# heat flow at the hot wall from the balance (more accurate than the slope at the wall): Nu = integral of grad T . grad(1-x) etc. = <conduction+transport> tested with (1-x)
X = ufl.SpatialCoordinate(m); N1 = 1-X[0]; nus = fem.form((KAPPA*d(g(T), g(N1))+(d(u, g(T))+(3*T-4*T1+T2)/(2*dt))*N1)/KAPPA*dx); en = fem.form(.5*d(u, u)*dx); hist = []; steps = int(round(end/dt))
for i in range(1, steps+1):
    S["current"](); S["heat"](); S["flow"](); S["pressure"](); S["repair"](); p.x.array[:] += q.x.array
    if i % 20 == 0: hist.append((i*dt, total(nus), total(en)))
    if i % (100 if n > 8 else 20) == 0 and C.rank == 0: print(f"t {i*dt:.2f} Nu {hist[-1][1]:.5f} E {hist[-1][2]:.6f} wall {time.time()-t0:.0f} s", flush=True)
    for z, z1, z2 in ((u, u1, u2), (T, T1, T2)): z2.x.array[:] = z1.x.array; z1.x.array[:] = z.x.array
H = np.array(hist); l = H[H[:, 0] > .9*end]; un = V2.dofmap.index_map.size_global*3+2*Q2.dofmap.index_map.size_global+Q1.dofmap.index_map.size_global
if C.rank == 0: R = dict(nusselt=float(H[-1, 1]), energy=float(H[-1, 2]), t_end=end, still_changing=float(max(np.ptp(l[:, 1])/H[-1, 1], np.ptp(l[:, 2])/H[-1, 2])), unknowns=int(un), wall=time.time()-t0); print("RESULT", f, R, "paper", PAPER[f]); json.dump(R, open(f"cube_{f}.json", "w"), indent=1); np.savetxt(f"history_{f}.txt", H)
