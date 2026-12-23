"""The liquid in FEniCSx: takes the movement of the beam, returns the forces on it. Steady flow, solved on the undeformed mesh with the movement as a map (like ../fenicsx/flag.py)."""
import json, time
import basix.ufl, numpy as np, precice, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from mpi4py import MPI
from petsc4py import PETSc
t0 = time.time(); d = np.load("liquid.npz"); m = mesh.create_mesh(MPI.COMM_WORLD, d["c"].astype(np.int64), d["x"], basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))); P2 = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,)); W = fem.functionspace(m, basix.ufl.mixed_element([P2, basix.ufl.element("Lagrange", "triangle", 1)])); V, vm = W.sub(0).collapse(); U = fem.functionspace(m, P2)
RHO, MU, SPEED = 1e3, 1., .2; w, u = fem.Function(W), fem.Function(U); v, p = ufl.split(w); a, q = ufl.TestFunctions(W); F = ufl.Identity(2)+ufl.grad(u); J, Fi = ufl.det(F), ufl.inv(F); G = ufl.dot(ufl.grad(v), Fi); dx = ufl.dx(metadata={"quadrature_degree": 6}); R = (RHO*J*ufl.dot(ufl.dot(G, v), a)+ufl.inner(J*MU*ufl.dot(G+G.T, Fi.T)-p*J*Fi.T, ufl.grad(a))-q*J*ufl.tr(G))*dx
wall = lambda x: np.isclose(x[1], 0) | np.isclose(x[1], .41); inflow = lambda x: np.isclose(x[0], 0); cyl = lambda x: np.hypot(x[0]-.2, x[1]-.2) < .0501; beam = lambda x: (x[0] > .24) & (x[0] < .6001) & (np.abs(x[1]-.2) < .0101) & ~cyl(x); m.topology.create_connectivity(1, 2)
gin, zero = fem.Function(V), fem.Function(V); on = lambda k: fem.locate_dofs_geometrical((W.sub(0), V), k); bc = [fem.dirichletbc(gin, on(inflow), W.sub(0))]+[fem.dirichletbc(zero, on(k), W.sub(0)) for k in (wall, cyl, beam)]; pb = NonlinearProblem(R, w, bcs=bc); s = NewtonSolver(MPI.COMM_WORLD, pb); s.rtol, s.atol, s.max_it = 1e-10, 1e-9, 25; s.krylov_solver.setType("preonly"); s.krylov_solver.getPC().setType("lu"); s.krylov_solver.getPC().setFactorSolverType("mumps")
def speed(k): gin.interpolate(lambda x: np.vstack([k*1.5*SPEED*4*x[1]*(.41-x[1])/.1681, 0*x[0]]))
uD, z = fem.Function(U), fem.Function(U); X = U.tabulate_dof_coordinates()[:, :2]; I = fem.locate_dofs_geometrical(U, beam); fixed = [fem.dirichletbc(z, fem.locate_dofs_geometrical(U, k)) for k in (wall, inflow, cyl, lambda x: np.isclose(x[0], 2.5))]; tu, tv = ufl.TrialFunction(U), ufl.TestFunction(U); h2 = ufl.CellDiameter(m)**-2; follow = LinearProblem(h2*ufl.inner(ufl.sym(ufl.grad(tu)), ufl.sym(ufl.grad(tv)))*ufl.dx, ufl.inner(z, tv)*ufl.dx, bcs=[fem.dirichletbc(uD, I)]+fixed, u=u, petsc_options=dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"))
form = fem.form(R); vm = np.array(vm).reshape(-1, 2); XV = V.tabulate_dof_coordinates()[:, :2]; order = [int(np.argmin(np.hypot(*(XV-x).T))) for x in X[I]]; body = np.where(cyl(XV.T) | beam(XV.T))[0]
def forces(): r = fem.assemble_vector(form).array; return -r[vm]                       # what is missing in the balance of the nodes on a wall is the force on it
for k in (.3, .6, 1.): speed(k); s.solve(w)
c = precice.Participant("Liquid", "precice-config.xml", 0, 1); ids = c.set_mesh_vertices("Liquid-Mesh", X[I]); c.initialize(); its, hist = 0, []
while c.is_coupling_ongoing():
    dt = c.get_max_time_step_size(); c.requires_writing_checkpoint(); uD.x.array.reshape(-1, 2)[I] = c.read_data("Liquid-Mesh", "Movement", ids, dt); follow.solve(); s.solve(w); f = forces(); c.write_data("Liquid-Mesh", "Force", ids, f[order]); hist.append([*f[body].sum(0), *f[order].sum(0)]); c.advance(dt); its += 1; c.requires_reading_checkpoint()
c.finalize(); V1 = fem.functionspace(m, basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))); o = {}
for n, g in (("v", w.sub(0).collapse()), ("u", u)): h = fem.Function(V1); h.interpolate(g); o[n] = h.x.array.reshape(-1, 2)
np.savez("fields_liquid.npz", x=V1.tabulate_dof_coordinates()[:, :2], tri=V1.dofmap.list, **o); r = dict(drag=hist[-1][0], lift=hist[-1][1], force_on_beam=hist[-1][2:], iterations=its, unknowns=len(w.x.array), wall=time.time()-t0, history=hist); json.dump(r, open("liquid.json", "w")); print("RESULT liquid", {k: v for k, v in r.items() if k != "history"})
