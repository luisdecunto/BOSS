"""FEniCSx with the vector potential A: B = curl A, edge elements of second order on bricks. A trace of a spring (K_) holds the part of A that carries no field. python team13_fx.py"""
import basix.ufl, ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from team13 import *
t0 = time.time(); n = [len(q)-1 for q in (X, Y, Z)]; m = mesh.create_box(MPI.COMM_WORLD, [[0, 0, 0], n], n, mesh.CellType.hexahedron)
for i, q in enumerate((X, Y, Z)): m.geometry.x[:, i] = np.interp(m.geometry.x[:, i], np.arange(len(q)), q)
V = fem.functionspace(m, ("N1curl", 2)); A = fem.Function(V); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); dx = ufl.dx(metadata=dict(quadrature_degree=5)); el = lambda s: basix.ufl.quadrature_element("hexahedron", value_shape=s, degree=5); Qv, Qt, Q1 = (fem.functionspace(m, el(s)) for s in ((3,), (3, 3), ())); H, D, w, T = fem.Function(Qv), fem.Function(Qt), fem.Function(Q1), fem.Function(Q1); xq = Q1.tabulate_dof_coordinates(); iron = steel(*xq.T); T.x.array[:] = coil(*xq.T); curl = fem.Expression(ufl.curl(A), Q1.element.interpolation_points); cells = np.arange(np.prod(n), dtype="i4"); K_ = 10.
R = fem.form(ufl.inner(H, ufl.curl(v))*dx+K_*ufl.inner(A, v)*dx-T*ufl.curl(v)[2]*dx); J = fem.form(ufl.inner(ufl.dot(D, ufl.curl(u)), ufl.curl(v))*dx+K_*ufl.inner(u, v)*dx); E_ = fem.form((w-T*ufl.curl(A)[2]+K_/2*ufl.inner(A, A))*dx); m.topology.create_connectivity(2, 3); outer = mesh.locate_entities_boundary(m, 2, lambda x: np.isclose(np.abs(x[0]), X[-1]) | np.isclose(np.abs(x[1]), Y[-1]) | np.isclose(x[2], Z[-1])); hold = fem.locate_dofs_topological(V, 2, outer)          # in the middle plane the field stands upright by itself
def law():
    B = curl.eval(m, cells).reshape(-1, 3); a = np.linalg.norm(B, axis=1); h = B/MU0; d = np.tile(np.eye(3)/MU0, (len(B), 1, 1)); W = a*a/2/MU0; i = np.where(iron)[0]; b = np.maximum(a[i], 1e-6); g = H_of_B(b); e = B[i]/b[:, None]; h[i] = (g/b)[:, None]*B[i]; d[i] = (g/b)[:, None, None]*np.eye(3)+(dH(b)-g/b)[:, None, None]*np.einsum("ni,nj->nij", e, e); W[i] = WB(b); H.x.array[:] = h.ravel(); D.x.array[:] = d.ravel(); w.x.array[:] = W; return fem.assemble_scalar(E_)
E = law(); M = petsc.create_matrix(J); k = PETSc.KSP().create(); k.setOperators(M); k.setType("preonly"); k.getPC().setType("cholesky"); k.getPC().setFactorSolverType("mumps"); M.setOption(PETSc.Mat.Option.SPD, True); print("cells", np.prod(n), "unknowns", V.dofmap.index_map.size_global, flush=True)
for it in range(60):
    b = petsc.assemble_vector(R); b.array[hold] = 0; M.zeroEntries(); petsc.assemble_matrix(M, J); M.assemble(); M.zeroRowsColumns(hold, 1.); s = b.duplicate(); k.solve(b, s); old = A.x.array.copy(); a = 1.
    while a > 1e-4:
        A.x.array[:] = old-a*s.array; e = law()
        if e <= E+1e-12*abs(E): break
        a /= 2
    print("step", it, "length", a, "energy %.10g" % e, "%.0f s" % (time.time()-t0), flush=True); b.destroy(); s.destroy()
    if abs(e-E) < 1e-9*abs(e) and a == 1: break
    E = e
def field(p):
    G = fem.functionspace(m, ("DQ", 2, (3,))); g = fem.Function(G); g.interpolate(fem.Expression(ufl.curl(A), G.element.interpolation_points)); c = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(geometry.bb_tree(m, 3), p), p); return g.eval(p, np.array([c.links(i)[0] for i in range(len(p))]))
if __name__ == "__main__":
    judge(field, V.dofmap.index_map.size_global, time.time()-t0)
    if os.environ.get("FIELDS"): a = np.linspace(-.14, .14, 169); z = np.linspace(0, .085, 52); gx, gz = np.meshgrid(a, z); P = lambda y: np.c_[gx.ravel(), np.full(gx.size, y), gz.ravel()]; np.savez_compressed("fields.npz", x=a, z=z, **{f"y{int(y*1e3)}": field(P(y)).reshape(*gx.shape, 3).astype("f4") for y in (.02, .04, .0201)})
