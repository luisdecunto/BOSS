"""FEniCSx: solves the beam for the present crack, quadratic triangles, plane strain. python crack_fx.py [TEST ...]"""
import sys, time
import numpy as np, ufl
from dolfinx import fem
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from holes import *
def solve(name, g):
    m = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2).mesh; g.finalize(); V = fem.functionspace(m, ("Lagrange", 2, (2,))); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); e = lambda w: ufl.sym(ufl.grad(w)); la = 2*G*NU/(1-2*NU); X = V.tabulate_dof_coordinates()[:, :2]; at = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)))
    bcs = [fem.dirichletbc(np.zeros(2), np.array([at(1, 0)], "i4"), V)]; Y, _ = V.sub(1).collapse(); r = fem.locate_dofs_geometrical((V.sub(1), Y), lambda x: np.hypot(x[0]-19, x[1]) < 1e-6); z = fem.Function(Y); bcs.append(fem.dirichletbc(z, r, V.sub(1))); a = fem.form(ufl.inner(2*G*e(u)+la*ufl.tr(e(u))*ufl.Identity(2), e(v))*ufl.dx); A = petsc.assemble_matrix(a, bcs=bcs); A.assemble(); b = A.createVecRight(); b.setValue(2*at(10, H)+1, -1.); b.assemble()
    k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); s = b.duplicate(); k.solve(b, s); U = s.array.reshape(-1, 2).copy(); [q.destroy() for q in (k, A, b, s)]
    if os.environ.get("FIELDS"): picture(name, m, V, U, e, la)
    return X, U
SHOTS = {}
def picture(name, m, V, U, e, la):                          # largest tension on a fixed grid around the holes, for the video
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    w = fem.Function(V); w.x.array[:] = U.ravel(); s = 2*G*e(w)+la*ufl.tr(e(w))*ufl.Identity(2); t = (s[0, 0]+s[1, 1])/2+ufl.sqrt(((s[0, 0]-s[1, 1])/2)**2+s[0, 1]**2); D = fem.functionspace(m, ("DG", 0)); f = fem.Function(D); f.interpolate(fem.Expression(t, D.element.interpolation_points)); x, c = m.geometry.x[:, :2], m.topology.connectivity(2, 0).array.reshape(-1, 3); g = m.geometry.dofmap[:, :3]; n = np.bincount(g.ravel(), np.repeat(f.x.array, 3), len(x))/np.maximum(np.bincount(g.ravel(), minlength=len(x)), 1); X, Y = np.meshgrid(np.linspace(3, 8, 200), np.linspace(0, 8, 320)); SHOTS.setdefault(name, []).append(LinearTriInterpolator(Triangulation(x[:, 0], x[:, 1], g), n)(X, Y).filled(np.nan).astype("f2"))
if __name__ == "__main__":
    t0 = time.time(); judge({t: grow(t, solve) for t in sys.argv[1:] or TESTS}, time.time()-t0)
    for t in SHOTS: np.savez_compressed(f"fields_{t}.npz", tension=np.array(SHOTS[t]))
