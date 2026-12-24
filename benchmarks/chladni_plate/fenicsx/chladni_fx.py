"""FEniCSx has no plate elements: thin plate theory (Kirchhoff) with ordinary cells of higher degree, where the kinks between cells are held closed by a weak term (interior penalty). python chladni_fx.py CELLS DEGREE"""
import sys, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
from slepc4py import SLEPc
from chladni import *
n, k = int(sys.argv[1]), int(sys.argv[2]); m = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral); V = fem.functionspace(m, ("Lagrange", k)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); N = ufl.FacetNormal(m); g = ufl.grad; H = lambda w: g(g(w)); I = ufl.Identity(2); X = V.tabulate_dof_coordinates()[:, :2]; q = np.rint(X*n); at = np.where(np.abs(X*n-q).max(1) < 1e-6)[0]; at = at[np.lexsort((q[at, 1], q[at, 0]))]          # corners of the cells
def run(nu, count):
    M = lambda w: (1-nu)*H(w)+nu*ufl.tr(H(w))*I; Mn = lambda w: ufl.avg(ufl.dot(ufl.dot(M(w), N), N)); kink = lambda w: ufl.jump(g(w), N); K = assemble_matrix(fem.form(ufl.inner(M(u), H(v))*ufl.dx+(-Mn(u)*kink(v)-Mn(v)*kink(u)+4*k**2*n*kink(u)*kink(v))*ufl.dS)); B = assemble_matrix(fem.form(u*v*ufl.dx)); K.assemble(); B.assemble()
    e = SLEPc.EPS().create(); e.setOperators(K, B); e.setProblemType(SLEPc.EPS.ProblemType.GHEP); e.setDimensions(count+3, 3*count); e.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE); e.setTarget(50.); st = e.getST(); st.setType("sinvert"); st.getKSP().setType("preonly"); st.getKSP().getPC().setType("lu"); st.getKSP().getPC().setFactorSolverType("mumps"); e.setTolerances(1e-10, 300); e.solve(); a = K.createVecRight(); out = []
    for i in range(e.getConverged()):
        s = e.getEigenpair(i, a).real
        if s > 1.: out.append((s**.5, a.array[at].reshape(n+1, n+1).copy()))
    return sorted(out, key=lambda q: q[0])[:count]
if __name__ == "__main__": judge(run, V.dofmap.index_map.size_global)
