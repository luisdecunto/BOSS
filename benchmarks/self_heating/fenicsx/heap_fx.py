"""FEniCSx: cells of second order (triangles, bricks for the cube). python heap_fx.py"""
import ufl
from dolfinx import fem, mesh as dm
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from heap import *
from shapes import *
KEEP = {}
def build(shape):
    w = MPI.COMM_WORLD; n = round(1/H)
    if shape == "slab": m = dm.create_rectangle(w, [[0, 0], [1, .1]], [n, 1])
    elif shape == "cube": m = dm.create_unit_cube(w, *[max(6, round(.4/H))]*3, dm.CellType.hexahedron)
    else: g = quarter(shape); m = gio.model_to_mesh(g.model, w, 0, gdim=2).mesh; g.finalize()
    V = fem.functionspace(m, ("Lagrange", 2)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); T = fem.Function(V); x = ufl.SpatialCoordinate(m); r = 2*ufl.pi*x[0] if shape == "ball" else 1.; dx = ufl.dx(metadata=dict(quadrature_degree=5)); hold = fem.locate_dofs_geometrical(V, outside[shape]); N = V.dofmap.index_map.size_local; free = np.setdiff1d(np.arange(N), hold); X = V.tabulate_dof_coordinates(); mid = int(np.where(free == np.hypot(*(X[:, :2]).T) .argmin() if shape != "cube" else free == np.abs(X).sum(1).argmin())[0][0]); csr = lambda f: fem.assemble_matrix(f).to_scipy()[free][:, free]
    F, A = fem.form(ufl.exp(T)*v*r*dx), fem.form(ufl.exp(T)*u*v*r*dx)
    def react(U): T.x.array[free] = U; return fem.assemble_vector(F).array[free].copy(), csr(A)
    KEEP[shape] = m, V, free; return Heap(csr(fem.form(ufl.inner(ufl.grad(u), ufl.grad(v))*r*dx)), csr(fem.form(u*v*r*dx)), react, mid), N
if __name__ == "__main__":
    main(build, 0)
    if os.environ.get("FIELDS"):                             # the roll in time, below and above the limit, for the video
        h, _ = build("roll"); m, V, free = KEEP["roll"]; out = {}
        for d in (1.9, 2.2): S = []; h.ignite(d, stop=2.5, shots=S); U = np.zeros((len(S), V.dofmap.index_map.size_local), "f4"); U[:, free] = [s[1] for s in S]; out[f"t{d}"], out[f"T{d}"] = np.array([s[0] for s in S]), U
        np.savez_compressed("fields.npz", X=V.tabulate_dof_coordinates()[:, :2], cells=V.dofmap.list[:, :3], **out)
