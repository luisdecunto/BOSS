"""FEniCSx: bricks, edge elements of second order. python team7_fx.py"""
import ufl, scipy.sparse as sp
from dolfinx import fem, geometry, mesh
from mpi4py import MPI
from team7 import *
import basix.ufl
t0 = time.time(); n = [len(q)-1 for q in (X, Y, Z)]; m = mesh.create_box(MPI.COMM_WORLD, [[0, 0, 0], n], n, mesh.CellType.hexahedron)
for i, q in enumerate((X, Y, Z)): m.geometry.x[:, i] = np.interp(m.geometry.x[:, i], np.arange(len(q)), q)
V = fem.functionspace(m, ("N1curl", 2)); D = fem.functionspace(m, ("DG", 0)); s = fem.Function(D); c = D.tabulate_dof_coordinates(); s.x.array[:] = np.where(plate(*c.T), SIGMA, AIR); u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
Q = fem.functionspace(m, basix.ufl.quadrature_element("hexahedron", degree=8)); T = fem.Function(Q); T.x.array[:] = coil(*Q.tabulate_dof_coordinates().T); dq = ufl.dx(metadata=dict(quadrature_degree=8)); dx = ufl.dx(metadata=dict(quadrature_degree=5))
def csr(a): A = fem.assemble_matrix(fem.form(a)); return A.to_scipy().tocsr()
K, M = csr(1/MU*ufl.inner(ufl.curl(u), ufl.curl(v))*dx), csr(s*ufl.inner(u, v)*dx); b = fem.assemble_vector(fem.form(T*ufl.curl(v)[2]*dq)).array; m.topology.create_connectivity(2, 3); hold = fem.locate_dofs_topological(V, 2, mesh.exterior_facet_indices(m.topology)); free = np.setdiff1d(np.arange(len(b)), hold); K, M, b = K[free][:, free], M[free][:, free], b[free]; print("cells", np.prod(n), "assembled in %.0f s" % (time.time()-t0), flush=True)
A = {}
for f in FREQ: A[f] = np.zeros(V.dofmap.index_map.size_local, complex); A[f][free] = solve(K, 2*np.pi*f*M, b)
tree = geometry.bb_tree(m, 3); P = fem.functionspace(m, ("DQ", 1, (3,))); e = fem.Expression(ufl.curl(fem.Function(V)), P.element.interpolation_points)
def cells(p): q = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(tree, p), p); return np.array([q.links(i)[0] for i in range(len(p))])
def full(what, p, f):                                        # B, or the current in the plate, at points
    p = np.asarray(p, float); C = cells(p); out = 0
    for part, w in ((A[f].real, 1), (A[f].imag, 1j)):
        g = fem.Function(V); g.x.array[:] = part
        if what == "B": h = fem.Function(fem.functionspace(m, ("DQ", 2, (3,)))); h.interpolate(fem.Expression(ufl.curl(g), h.function_space.element.interpolation_points)); g = h
        out = out+w*g.eval(p, C)
    return out if what == "B" else -2j*np.pi*f*SIGMA*out
judge(lambda w, p, f: full(w, p, f)[:, 2 if w == "B" else 1], time.time()-t0)
if os.environ.get("FIELDS"):
    x = np.linspace(.001, .293, 98); a, b = np.meshgrid(x, x); p = np.c_[a.ravel(), b.ravel(), np.full(a.size, .019-1e-6)]; J = full("J", p, 50); J[~plate(*p.T)] = 0; h = [np.linspace(-.05, .35, 134), np.linspace(-.05, .2, 84)]; a, b = np.meshgrid(*h); np.savez_compressed("fields.npz", J=J.reshape(98, 98, 3).astype("c8"), B=full("B", np.c_[a.ravel(), np.full(a.size, .0721), b.ravel()], 50).reshape(84, 134, 3).astype("c8"))
print("%.0f s" % (time.time()-t0))
