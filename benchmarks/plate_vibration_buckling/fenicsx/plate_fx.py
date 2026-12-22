"""FEniCSx has no plate elements: thin plate theory (Kirchhoff) with ordinary cubic cells, where the kinks between cells are held closed by a weak term (interior penalty). python plate_fx.py CELLS DEGREE"""
import json, math, sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
from petsc4py import PETSc
from slepc4py import SLEPc
n, k = int(sys.argv[1]), int(sys.argv[2]); E, nu, h, rho = 2.1e11, .3, .01, 7800.; D = E*h**3/12/(1-nu**2); t0 = time.time(); m = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral); V = fem.functionspace(m, ("Lagrange", k)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); N = ufl.FacetNormal(m); g = ufl.grad; H = lambda w: g(g(w)); I = ufl.Identity(2)
M = lambda w: (1-nu)*H(w)+nu*ufl.tr(H(w))*I; Mn = lambda w: ufl.avg(ufl.dot(ufl.dot(M(w), N), N)); kink = lambda w: ufl.jump(g(w), N); a = ufl.inner(M(u), H(v))*ufl.dx+(-Mn(u)*kink(v)-Mn(v)*kink(u)+4*k**2*n*kink(u)*kink(v))*ufl.dS          # divided by D
m.topology.create_connectivity(1, 2); edge = fem.locate_dofs_topological(V, 1, mesh.exterior_facet_indices(m.topology)); bc = fem.dirichletbc(np.float64(0), edge, V); K = assemble_matrix(fem.form(a), bcs=[bc]); K.assemble()
def modes(b, num):                                           # smallest solutions of K x = s B x
    B = assemble_matrix(fem.form(b), bcs=[bc], diag=0.); B.assemble(); e = SLEPc.EPS().create(); e.setOperators(K, B); e.setProblemType(SLEPc.EPS.ProblemType.GHEP); e.setDimensions(num, 40); e.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE); e.setTarget(1.); st = e.getST(); st.setType("sinvert"); st.getKSP().setType("preonly"); st.getKSP().getPC().setType("lu"); st.getKSP().getPC().setFactorSolverType("mumps"); e.setTolerances(1e-10, 200); e.solve(); return sorted(e.getEigenvalue(i).real for i in range(e.getConverged()))[:num]
f = [math.sqrt(s*D/rho/h)/2/math.pi for s in modes(u*v*ufl.dx, 6)]; ex = sorted(math.pi/2*(a*a+b*b)*math.sqrt(D/rho/h) for a in range(1, 5) for b in range(1, 5))[:6]; c = modes(u.dx(0)*v.dx(0)*ufl.dx, 1)[0]*D; cx = 4*math.pi**2*D
d = dict(freq=f, freq_exact=ex, freq_max_error=max(abs(a/b-1) for a, b in zip(f, ex)), critical=c, exact=cx, error=c/cx-1, unknowns=V.dofmap.index_map.size_global, wall=time.time()-t0); json.dump(d, open(f"plate_{n}.json", "w")); print("RESULT", n, k, d)
