"""FEniCSx: squares, quadratic velocity with linear pressure that jumps between cells. python box_fx.py"""
import ufl, basix.ufl, scipy.sparse as sp
from dolfinx import fem, geometry, mesh as dm
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from box import *
t0 = time.time(); m = dm.create_rectangle(MPI.COMM_WORLD, [[0, 0], [N, N]], [N, N], dm.CellType.quadrilateral); m.geometry.x[:, :2] = np.interp(m.geometry.x[:, :2], np.arange(N+1), LINE); cell = m.basix_cell()
V = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", cell, 2, shape=(2,)), basix.ufl.element("DPC", cell, 1, discontinuous=True)])); z, t, dz = fem.Function(V), ufl.TestFunction(V), ufl.TrialFunction(V); u, p = ufl.split(z); D = 2*ufl.sym(ufl.grad(u)); g = ufl.sqrt(.5*ufl.inner(D, D)+1e-14); bn = fem.Constant(m, 0.); dx = ufl.dx(metadata=dict(quadrature_degree=6)); E = (.5*g**2+bn*(g+ufl.exp(-M*g)/M))*dx; R = ufl.derivative(E-p*ufl.div(u)*dx-1e-10*p*p*dx, z, t); Rf, Jf, Ef = fem.form(R), fem.form(ufl.derivative(R, z, dz)), fem.form(E)
W, back = V.sub(0).collapse(); back = np.asarray(back); X = W.tabulate_dof_coordinates(); wall = (np.minimum(X[:, :2], 1-X[:, :2]).min(1) < 1e-9); lid = np.where((X[:, 1] > 1-1e-9) & (X[:, 0] > 1e-9) & (X[:, 0] < 1-1e-9))[0]; B = back.reshape(-1); fixed = np.r_[B[2*np.where(wall)[0]], B[2*np.where(wall)[0]+1]].astype("i4"); free = np.setdiff1d(np.arange(len(z.x.array)), fixed); z.x.array[B[2*lid]] = 1.; A = petsc.create_matrix(Jf); k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps")
def power(v): z.x.array[:] = v; return fem.assemble_scalar(Ef)
def system(v):
    z.x.array[:] = v; b = petsc.assemble_vector(Rf); r = b.array.copy(); b.destroy(); A.zeroEntries(); petsc.assemble_matrix(A, Jf); A.assemble(); A.zeroRowsColumns(fixed, 1.)
    def solve(f): q, s = A.createVecRight(), A.createVecRight(); q.array[free] = f; k.solve(q, s); w = s.array[free].copy(); q.destroy(); s.destroy(); return w
    return r, solve
S = fem.functionspace(m, ("Lagrange", 2)); a, b = ufl.TrialFunction(S), ufl.TestFunction(S); edge = fem.locate_dofs_geometrical(S, lambda x: np.minimum(np.minimum(x[0], 1-x[0]), np.minimum(x[1], 1-x[1])) < 1e-9); flow = petsc.LinearProblem(ufl.inner(ufl.grad(a), ufl.grad(b))*ufl.dx, (u[1].dx(0)-u[0].dx(1))*b*ufl.dx, bcs=[fem.dirichletbc(0., edge, S)], petsc_options_prefix="psi_", petsc_options=dict(ksp_type="preonly", pc_type="lu")); solid = fem.form(ufl.conditional(ufl.lt(g+bn*(1-ufl.exp(-M*g)), bn), 1., 0.)*dx); tree = geometry.bb_tree(m, 2)
def along(f, q): c = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(tree, q), q); return f.eval(q, np.array([c.links(i)[0] for i in range(len(q))])).reshape(len(q), -1)
runs, v, F = {}, z.x.array.copy(), []
for q in BN:
    bn.value = q; v, n = newton(system, power, v, free); z.x.array[:] = v; w = z.sub(0).collapse(); psi = flow.solve(); psi = psi[0] if isinstance(psi, tuple) else psi; uu = lambda y, w=w: along(w, np.c_[np.full(len(y), .5), y, 0*y])[:, 0]; print("Bn", q, "steps", n, "%.0f s" % (time.time()-t0), flush=True); yy = np.linspace(.5, .999, 4000); a_ = np.abs(along(psi, np.c_[0*yy+.5, yy, 0*yy])[:, 0]); i = int(a_.argmax()); runs[q] = dict(u=uu, centre=(yy[i], a_[i]), solid=fem.assemble_scalar(solid))
    if os.environ.get("FIELDS"): c = np.linspace(.002, .998, 200); gx, gy = np.meshgrid(c, c); pts = np.c_[gx.ravel(), gy.ravel(), 0*gx.ravel()]; G = fem.functionspace(m, ("DQ", 1)); h = fem.Function(G); h.interpolate(fem.Expression(g, G.element.interpolation_points)); F.append((q, along(w, pts).reshape(200, 200, 2).astype("f4"), along(psi, pts).reshape(200, 200).astype("f4"), along(h, pts).reshape(200, 200).astype("f4")))
judge("fenicsx", {q: runs[q] for q in runs}, len(v), time.time()-t0)
if F: np.savez_compressed("fields.npz", bn=np.array([f[0] for f in F]), u=np.array([f[1] for f in F]), psi=np.array([f[2] for f in F]), rate=np.array([f[3] for f in F]))
