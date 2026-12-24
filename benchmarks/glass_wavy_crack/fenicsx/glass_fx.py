"""FEniCSx: thermal stress in the cracked strip for several places of the water surface at once (one matrix), quadratic triangles, plane stress. python glass_fx.py start|8.44|9.52"""
import numpy as np, ufl
from dolfinx import fem
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from glass import *
LAST, SHOTS = [], []
def solve(name, g, L, fronts, P):
    m = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2).mesh; g.finalize(); V = fem.functionspace(m, ("Lagrange", 2, (2,))); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); e = lambda w: ufl.sym(ufl.grad(w)); X = V.tabulate_dof_coordinates()[:, :2]; at = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y))); c = fem.Constant(m, 0.); x = ufl.SpatialCoordinate(m)
    a = fem.form((2*G*ufl.inner(e(u), e(v))+NU/(1-NU**2)*ufl.tr(e(u))*ufl.div(v))*ufl.dx); T = 1-ufl.exp(-P*ufl.max_value(x[0]-c, 0)); b = fem.form(1/(1-NU)*T*ufl.div(v)*ufl.dx(metadata=dict(quadrature_degree=6))); A = petsc.assemble_matrix(a); A.assemble(); hold = np.array([2*at(L, -1), 2*at(L, -1)+1, 2*at(L, 1)], "i4"); A.zeroRowsColumns(hold, 1.)          # three values held against moving as a whole
    k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); U = []; s = A.createVecRight()
    for f in fronts: c.value = f; q = petsc.assemble_vector(b); q.array[hold] = 0; k.solve(q, s); U.append(s.array.reshape(-1, 2).copy()); q.destroy()
    [q.destroy() for q in (k, A, s)]; LAST[:] = m, V, e, P; return X, np.array(U)
def picture(tip, front, U):                                  # largest tension on a fixed grid, for the video
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    m, V, e, P = LAST; w = fem.Function(V); w.x.array[:] = U.ravel(); x = ufl.SpatialCoordinate(m); T = 1-ufl.exp(-P*ufl.max_value(x[0]-front, 0)); s = 2*G*e(w)+(NU/(1-NU**2)*ufl.tr(e(w))-T/(1-NU))*ufl.Identity(2); t = (s[0, 0]+s[1, 1])/2+ufl.sqrt(((s[0, 0]-s[1, 1])/2)**2+s[0, 1]**2); D = fem.functionspace(m, ("DG", 0)); f = fem.Function(D); f.interpolate(fem.Expression(t, D.element.interpolation_points)); X = m.geometry.x[:, :2]; g = m.geometry.dofmap[:, :3]; n = np.bincount(g.ravel(), np.repeat(f.x.array, 3), len(X))/np.maximum(np.bincount(g.ravel(), minlength=len(X)), 1); a, b = np.meshgrid(np.linspace(1.5, 7, 440), np.linspace(-1, 1, 160)); SHOTS.append((*tip, front, LinearTriInterpolator(Triangulation(X[:, 0], X[:, 1], g), n)(a, b).filled(np.nan).astype("f2")))
if __name__ == "__main__":
    main(solve, picture if os.environ.get("FIELDS") else None)
    if SHOTS: np.savez_compressed(f"fields_{sys.argv[1]}.npz", state=np.array([q[:3] for q in SHOTS]), tension=np.array([q[3] for q in SHOTS]))
