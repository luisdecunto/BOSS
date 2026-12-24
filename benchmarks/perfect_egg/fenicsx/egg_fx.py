"""FEniCSx: triangles of second order, second order in time (BDF2, started again when the water changes). python egg_fx.py"""
import sys, ufl
from dolfinx import fem, geometry
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from egg import *
def cook(shape, methods, shots=None):
    g = mesh(shape, shape); D = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2); g.finalize(); m = D.mesh; V = fem.functionspace(m, ("Lagrange", 2)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); r = ufl.SpatialCoordinate(m)[0]; dx = ufl.dx(subdomain_data=D.cell_tags, metadata=dict(quadrature_degree=5)); ds = ufl.ds(subdomain_data=D.facet_tags, metadata=dict(quadrature_degree=5)); P = {1: "yolk", 2: "white"}; mat = lambda a: (lambda A: (A.assemble(), A)[1])(petsc.assemble_matrix(fem.form(a))); K = mat(sum(LAM[n]*ufl.inner(ufl.grad(u), ufl.grad(v))*r*dx(i) for i, n in P.items())+FILM*u*v*r*ds(3)); M = mat(sum(RHOC[n]*u*v*r*dx(i) for i, n in P.items())); f = petsc.assemble_vector(fem.form(FILM*v*r*ds(3))); S = {}
    for c in (1., 1.5): A = K.copy(); A.axpy(c/DT, M); k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); S[c] = k
    pts = np.array([[0, 0, 0], [RW, 0, 0]], float); c = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(geometry.bb_tree(m, 2), pts), pts); at = [c.links(i)[0] for i in (0, 1)]; T = fem.Function(V); out = {}; b, x = f.duplicate(), f.duplicate()
    for k in methods:
        T.x.array[:] = START; t = 0.; H = [(0., START, START)]; keep = [T.x.array.astype("f4").copy()]
        for L, w in METHODS[k]:
            old = None
            for _ in range(round(L/DT)):
                now = T.x.array.copy(); x.array[:] = now if old is None else 2*now-.5*old; M.mult(x, b); b.scale(1/DT); b.axpy(w, f); S[1. if old is None else 1.5].solve(b, x); T.x.array[:] = x.array; old = now; t += DT; H.append((t, *T.eval(pts, at)[:, 0])); keep.append(T.x.array.astype("f4").copy()) if round(t/DT) % round(15/DT) == 0 else None
        out[k] = np.array(H)
        if shots is not None: shots[k] = np.array(keep)
    return out, V
if __name__ == "__main__":
    t0 = time.time(); H, V = cook("ball", METHODS); judge(H, V.dofmap.index_map.size_global, time.time()-t0)
    if os.environ.get("FIELDS"): Z = {}; H, V = cook("egg", ("boil", "bath65", "periodic", "three"), Z); np.savez_compressed("fields.npz", X=V.tabulate_dof_coordinates()[:, :2], cells=V.dofmap.list[:, :3], **Z, **{"h_"+k: v for k, v in H.items()})
