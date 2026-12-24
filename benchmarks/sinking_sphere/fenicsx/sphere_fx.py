"""FEniCSx: the mesh moves with the sphere and is squeezed below it and pulled above it. Quadratic speeds, linear pressure. python sphere.py, then python sphere_fx.py"""
import basix.ufl, ufl
from dolfinx import fem, mesh as dm
from dolfinx.fem import petsc
from mpi4py import MPI
from sphere import *
t0 = time.time(); d = np.load("mesh.npz"); el = basix.ufl.element; m = dm.create_mesh(MPI.COMM_WORLD, d["t"].astype("i8"), el("Lagrange", "triangle", 1, shape=(2,)), d["x"]); V = fem.functionspace(m, basix.ufl.mixed_element([el("Lagrange", "triangle", 2, shape=(2,)), el("Lagrange", "triangle", 1)])); S = fem.functionspace(m, ("Lagrange", 1)); r = ufl.SpatialCoordinate(m)[0]; (u, p), (v, q) = ufl.TrialFunctions(V), ufl.TestFunctions(V); u1, u2 = (fem.Function(V) for _ in range(2)); w = fem.Function(S); C = {k: fem.Constant(m, 0.) for k in "rho mu dt b0 b1 b2 e0 e1".split()}
o, o2 = ufl.split(u1)[0], ufl.split(u2)[0]; a = C["e0"]*o+C["e1"]*o2-ufl.as_vector((0, w)); div = lambda u: ufl.div(u)+u[0]/r; eps = lambda u: ufl.sym(ufl.grad(u)); R_, dx = 2*np.pi*r, ufl.dx(metadata=dict(quadrature_degree=5)); LEFT = fem.form((C["rho"]*ufl.dot(C["b0"]/C["dt"]*u+ufl.grad(u)*a, v)+2*C["mu"]*(ufl.inner(eps(u), eps(v))+u[0]*v[0]/r**2)-p*div(v)-q*div(u))*R_*dx); RIGHT = fem.form(-C["rho"]/C["dt"]*ufl.dot(C["b1"]*o+C["b2"]*o2, v)*R_*dx)
Z = m.geometry.x[:, 1].copy(); ZS = S.tabulate_dof_coordinates()[:, 1].copy(); F = lambda f: dm.locate_entities_boundary(m, 1, f); on = lambda x: np.hypot(x[0], x[1]-START) < RS*1.0001; wall = lambda x: np.isclose(x[0], WIDE) | np.isclose(x[1], 0) | np.isclose(x[1], H); dof = lambda s, f: fem.locate_dofs_topological(s, 1, F(f)); U = V.sub(0); tie = np.asarray(dof(U.sub(1), on)); zero = np.unique(np.r_[dof(U, wall), dof(U.sub(0), on), dof(U.sub(0), lambda x: np.isclose(x[0], 0)), dof(V.sub(1), lambda x: np.isclose(x[1], H) & (x[0] > WIDE-6))[:1]]); tie = np.setdiff1d(tie, zero); n = V.dofmap.index_map.size_global
def matrix(s, W, old, older, dt, b):
    m.geometry.x[:, 1] = move(Z, s)[0]; w.x.array[:] = -W*move(ZS, s)[1]; u1.x.array[:] = old; u2.x.array[:] = older; C["dt"].value = dt; C["b0"].value, C["b1"].value, C["b2"].value = b; C["e0"].value, C["e1"].value = (1, 0) if b[0] == 1 else (2, -1); K = petsc.assemble_matrix(LEFT); K.assemble(); f = petsc.assemble_vector(RIGHT); A = sp.csr_matrix(K.getValuesCSR()[::-1], shape=(n, n)); g = f.array.copy(); K.destroy(); f.destroy(); return A, g
runs, pic = {}, []
for k in os.environ.get("ONLY", "E1 E2 E3 E4").split():
    C["rho"].value, C["mu"].value = CASES[k]["rho"], CASES[k]["mu"]; pic = []; runs[k] = sink(k, n, None, tie, zero, None, matrix, (5, lambda s, y: pic.append((s, y.copy())))); print(k, runs[k][:, 2].max(), len(runs[k]), "%.0f s" % (time.time()-t0), flush=True)
    if k in ("E1", "E4"): Q, mp = U.collapse(); m.geometry.x[:, 1] = Z; np.savez_compressed(f"fields_{k}.npz", x=Q.tabulate_dof_coordinates()[:, :2], s=[q[0] for q in pic], u=np.array([q[1][np.ravel(mp)].reshape(-1, 2) for q in pic]).astype("f4"))
judge(runs, n, time.time()-t0)
