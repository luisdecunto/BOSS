"""FEniCSx: tube wall under steady pull and heating cycles, plane stress, plastic law from lib/plasticity.py. python bree_fx.py CELLS"""
import json, os, sys, time; sys.path.insert(0, os.environ["BLOSS_LIB"])
import basix, basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
from petsc4py import PETSc
from bree import *
from plasticity import plane_stress
n = int(sys.argv[1]); H = .2; m = mesh.create_rectangle(MPI.COMM_WORLD, [[-.5, 0], [.5, H]], [n, 2], mesh.CellType.quadrilateral); V = fem.functionspace(m, ("Lagrange", 2, (2,))); md = dict(quadrature_degree=5, quadrature_scheme="default"); dx = ufl.dx(metadata=md); qe = lambda s: basix.ufl.quadrature_element("quadrilateral", value_shape=s, degree=5); S, D = fem.Function(fem.functionspace(m, qe((3,)))), fem.Function(fem.functionspace(m, qe((3, 3)))); u, a, v = fem.Function(V), ufl.TrialFunction(V), ufl.TestFunction(V)
eps = lambda w: ufl.as_vector([w[0].dx(0), w[1].dx(1), w[0].dx(1)+w[1].dx(0)]); pts = basix.make_quadrature(basix.CellType.quadrilateral, 5)[0]; cells = np.arange(m.topology.index_map(2).size_local, dtype=np.int32); ex = fem.Expression(eps(u), pts); xq = fem.Expression(ufl.SpatialCoordinate(m), pts).eval(m, cells).reshape(-1, 2)[:, 0]; tf = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[1], H)); ds = ufl.ds(m, subdomain_data=mesh.meshtags(m, 1, np.sort(tf), np.ones(len(tf), np.int32))); pull = fem.Constant(m, 0.); kap = 1e4*E          # the last term keeps the top flat, as in a long tube
A_ = fem.form(ufl.inner(ufl.dot(D, eps(a)), eps(v))*dx+kap*a[1].dx(0)*v[1].dx(0)*ds(1)); L_ = fem.form(ufl.inner(S, eps(v))*dx+kap*u[1].dx(0)*v[1].dx(0)*ds(1)-pull*v[1]*ds(1)); at = lambda k, f: fem.dirichletbc(np.float64(0), fem.locate_dofs_geometrical((V.sub(k), V.sub(k).collapse()[0]), f)[0], V.sub(k)); bcs = [at(1, lambda x: np.isclose(x[1], 0)), at(0, lambda x: np.isclose(x[1], 0) & np.isclose(x[0], -.5))]
ks = PETSc.KSP().create(); ks.setType("preonly"); ks.getPC().setType("lu"); ks.getPC().setFactorSolverType("mumps"); X = V.tabulate_dof_coordinates(); tip = 2*int(np.argmin(np.hypot(X[:, 0], X[:, 1]-H)))+1; res, t0 = {}, time.time(); _, row = np.unique(xq.round(9), return_index=True); F = dict(x=xq[row])
for name, (Xb, Yb) in CASES.items():
    u.x.array[:] = 0; ep = np.zeros((len(xq), 3)); th = thermal(Yb, xq); T = [0.]; its = 0; hist = []; prof = []
    for lam, hot in [(k/4, 0.) for k in range(1, 5)]+[(1., h) for _ in range(NC) for h in np.r_[np.linspace(0, 1, 11)[1:], np.linspace(1, 0, 11)[1:]]]:
        pull.value = lam*Xb*SY; shift = np.outer(hot*th, [1., 1., 0.])
        for k in range(40):
            s, d, new = plane_stress(ex.eval(m, cells).reshape(-1, 3)-shift, ep, E, .3, SY); S.x.array[:] = s.ravel(); D.x.array[:] = d.ravel(); r = fem.assemble_vector(L_); b = r.array.copy()
            for q in bcs: b[q.dof_indices()[0]] = 0
            if k and np.abs(b).max() < 1e-9*SY: break
            A = assemble_matrix(A_, bcs=bcs); A.assemble(); ks.setOperators(A); y = A.createVecRight(); ks.solve(PETSc.Vec().createWithArray(-b), y); u.x.array[:] += y.array; its += 1
        else: raise RuntimeError(f"no convergence, {name} {lam} {hot}")
        ep = new; prof.append(s[row, 1]/SY); hist.append((lam, float(hot), float(u.x.array[tip]/H*E/SY)))
    F[name] = np.array(prof, "f4"); cold = [h[2] for h in hist if h[0] == 1. and h[1] == 0.]; g = cold[-1]-cold[-2]; ex_ = growth(Xb, Yb); res[name] = dict(X=Xb, Y=Yb, growth=g, exact=ex_, error=g/ex_-1 if ex_ else g, newton=its, history=hist); print("RESULT", name, {a: b for a, b in res[name].items() if not isinstance(b, list)}, flush=True)
np.savez_compressed(f"fields_bree_{n}.npz", **F); json.dump(dict(cases=res, unknowns=len(u.x.array), wall=time.time()-t0), open(f"bree_{n}.json", "w"))
