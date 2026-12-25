"""FEniCSx: triangles of second order, Newton with the distance of the rings as one more unknown. python film_fx.py [N]"""
import sys
import scipy.sparse as sp, scipy.sparse.linalg as sl, ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from film import *
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24; t0 = time.time(); C = MPI.COMM_WORLD; g = ufl.grad
def mat(f): A = fem.assemble_matrix(fem.form(f)); A.scatter_reverse(); return A.to_scipy().tocsr()
vec = lambda f: fem.assemble_vector(fem.form(f)).array.copy()
# 1: rings
m = mesh.create_rectangle(C, [[0, 0], [np.pi/2, 1]], [N, 2*N], mesh.CellType.triangle); V = fem.functionspace(m, ("Lagrange", 2)); r, v = fem.Function(V), ufl.TestFunction(V); du = ufl.TrialFunction(V); Hc = fem.Constant(m, .1); H = ufl.variable(Hc); area = ufl.sqrt(r**2*(H**2+r.dx(1)**2)+H**2*r.dx(0)**2)*ufl.dx(metadata=dict(quadrature_degree=8)); low = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[1], 0)); tag = mesh.meshtags(m, 1, np.sort(low), np.ones(len(low), "i4")); ds = ufl.Measure("ds", m, subdomain_data=tag)
R = ufl.derivative(area, r, v); K, B, EDGE, AR = fem.form(ufl.derivative(R, r, du)), None, vec(v*ds(1))/(np.pi/2), fem.form(area); pull = ufl.sqrt(r**2*(H**2+r.dx(1)**2)+H**2*r.dx(0)**2); dH = ufl.diff(pull, H)*ufl.dx(metadata=dict(quadrature_degree=8)); DB = fem.form(ufl.derivative(dH, r, v)); PULL = fem.form(dH); keep = np.setdiff1d(np.arange(len(r.x.array)), fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[1], 1))); r.interpolate(lambda x: .995+.005*x[1]**2); Rf = fem.form(R); hs, F, S, keepers = [], [], [], []
for a in NECKS:
    for it in range(30):
        q, b, A = fem.assemble_vector(Rf).array, fem.assemble_vector(DB).array, fem.assemble_matrix(K).to_scipy().tocsr(); rhs = np.r_[q[keep], EDGE@r.x.array-a]; J = sp.bmat([[A[keep][:, keep], b[keep][:, None]], [EDGE[keep][None], None]], "csc"); d = sl.spsolve(J, rhs); k = min(1., .3*r.x.array.min()/abs(d[:-1]).max()); r.x.array[keep] -= k*d[:-1]; Hc.value -= k*d[-1]
        if abs(d).max() < 1e-10: break
    assert it < 29, a; hs.append(2*float(Hc.value)); F.append(4*fem.assemble_scalar(PULL)); S.append(8*fem.assemble_scalar(AR)); keepers.append(r.x.array.copy()); print(f"neck {a:.3f} distance {hs[-1]:.6f} exact {distance(a):.6f}", flush=True)
n1 = len(r.x.array); X = V.tabulate_dof_coordinates(); o = np.where(np.isclose(X[:, 0], 0))[0]; o = o[X[o, 1].argsort()]
# 2: frame
m2 = mesh.create_unit_square(C, 2*N, 2*N); W = fem.functionspace(m2, ("Lagrange", 2)); z, v = fem.Function(W), ufl.TestFunction(W); z.interpolate(lambda x: FRAME(x[0], x[1])); m2.topology.create_connectivity(1, 2); keep = np.setdiff1d(np.arange(len(z.x.array)), fem.locate_dofs_topological(W, 1, mesh.exterior_facet_indices(m2.topology))); E = ufl.sqrt(1+ufl.inner(g(z), g(z)))*ufl.dx(metadata=dict(quadrature_degree=8)); R = ufl.derivative(E, z, v); Rf, K = fem.form(R), fem.form(ufl.derivative(R, z, ufl.TrialFunction(W))); start = fem.assemble_scalar(fem.form(E))
for it in range(30):
    d = sl.spsolve(fem.assemble_matrix(K).to_scipy().tocsc()[keep][:, keep], fem.assemble_vector(Rf).array[keep]); z.x.array[keep] -= d
    if abs(d).max() < 1e-11: break
judge(hs, F, S, fem.assemble_scalar(fem.form(E)), n1+len(z.x.array), time.time()-t0, start=start); np.savez_compressed("fields.npz", s=X[o, 1], r=np.array(keepers)[:, o], h=hs, a=NECKS, x=W.tabulate_dof_coordinates()[:, :2], z=z.x.array)
