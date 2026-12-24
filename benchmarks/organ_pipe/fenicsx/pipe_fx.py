"""FEniCSx: triangles of third order. python pipe_fx.py"""
import basix.ufl, ufl
from dolfinx import fem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from pipe import *
g = mesh("pipe"); D = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2); g.finalize(); m = D.mesh; V = fem.functionspace(m, ("Lagrange", 3)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); y = ufl.SpatialCoordinate(m)[1]; dx = ufl.dx(metadata=dict(quadrature_degree=8)); ds = ufl.ds(subdomain_data=D.facet_tags)
Q = fem.functionspace(m, basix.ufl.quadrature_element("triangle", value_shape=(3,), degree=8)); c = fem.Function(Q); X = Q.tabulate_dof_coordinates(); form = fem.form((c[0]*u.dx(0)*v.dx(0)+c[1]*u.dx(1)*v.dx(1)+c[2]*u*v)*dx); csr = lambda a: fem.assemble_matrix(a).to_scipy().tocsr().copy()
def matrix(f): c.x.array[:] = np.stack(f(X[:, 0], X[:, 1]), 1).ravel(); return csr(form)
back = csr(fem.form(u*v*y*ds(2))), fem.assemble_vector(fem.form(v*y*ds(2))).array.copy(); keep = {}
judge(matrix, back, V.dofmap.index_map.size_global, lambda k, p: keep.update({f"p{k:g}": p.astype("c8")}))
if os.environ.get("FIELDS"): W = fem.functionspace(m, ("Lagrange", 1)); a, b = fem.Function(V), fem.Function(W); out = {}; [(a.x.array.__setitem__(slice(None), f(p)), b.interpolate(a), out.update({n+s: b.x.array.astype("f4").copy()})) for n, p in keep.items() for s, f in (("r", np.real), ("i", np.imag))]; np.savez_compressed("fields.npz", X=W.tabulate_dof_coordinates()[:, :2], cells=W.dofmap.list, **out)
