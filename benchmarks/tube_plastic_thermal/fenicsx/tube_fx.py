"""FEniCSx, thick tube (radii 1, 2), axisymmetric, plastic law from lib/plasticity.py. Integration with 3 x 3 points: with 2 x 2 the 9-node cells have movements without any stiffness. a) Collapse pressure. b) Thermal stress of a tube hot inside. python tube_fx.py CELLS"""
import json, math, os, sys, time; sys.path.insert(0, os.environ["BLOSS_LIB"])
import basix, basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, assemble_matrix
from mpi4py import MPI
from petsc4py import PETSc
from plasticity import solid
n = int(sys.argv[1]); E, nu, sy, al, dT, H = 2.1e11, .3, 2.5e8, 1.2e-5, 100., .2; t0 = time.time(); m = mesh.create_rectangle(MPI.COMM_WORLD, [[1, 0], [2, H]], [n, 2], mesh.CellType.quadrilateral); V = fem.functionspace(m, ("Lagrange", 2, (2,))); dx = ufl.dx(metadata=dict(quadrature_degree=5, quadrature_scheme="default")); r = ufl.SpatialCoordinate(m)[0]; qe = lambda s: basix.ufl.quadrature_element("quadrilateral", value_shape=s, degree=5); S, D = fem.Function(fem.functionspace(m, qe((4,)))), fem.Function(fem.functionspace(m, qe((4, 4)))); u, a, v = fem.Function(V), ufl.TrialFunction(V), ufl.TestFunction(V)
eps = lambda w: ufl.as_vector([w[0].dx(0), w[0]/r, w[1].dx(1), w[0].dx(1)+w[1].dx(0)]); pts = basix.make_quadrature(basix.CellType.quadrilateral, 5)[0]; cells = np.arange(m.topology.index_map(2).size_local, dtype=np.int32); ex = fem.Expression(eps(u), pts); A_, L_ = fem.form(ufl.inner(ufl.dot(D, eps(a)), eps(v))*r*dx), fem.form(ufl.inner(S, eps(v))*r*dx)
dofs = lambda k, f: fem.locate_dofs_geometrical((V.sub(k), V.sub(k).collapse()[0]), f)[0]; flat = [fem.dirichletbc(np.float64(0), dofs(1, lambda x, z=z: np.isclose(x[1], z)), V.sub(1)) for z in (0, H)]; inner = dofs(0, lambda x: np.isclose(x[0], 1)); push = fem.Constant(m, 0.); bcs = flat+[fem.dirichletbc(push, inner, V.sub(0))]; ks = PETSc.KSP().create(); ks.setType("preonly"); ks.getPC().setType("lu"); ks.getPC().setFactorSolverType("mumps")
ep = np.zeros((9*len(cells), 4)); us, ps = np.r_[np.linspace(0, 4e-3, 41)[1:], np.linspace(4e-3, 8e-3, 11)[1:]], []; last = 0.
for U in us:
    push.value = U-last; last = U
    for k in range(40):
        s, d, new = solid(ex.eval(m, cells).reshape(-1, 4), ep, E, nu, sy); S.x.array[:] = s.ravel(); D.x.array[:] = d.ravel(); f = fem.assemble_vector(L_).array.copy(); b = -f.copy(); fixed = np.concatenate([q.dof_indices()[0] for q in bcs])
        if k and np.abs(np.delete(b, fixed)).max() < 1e-9*sy: break
        A = assemble_matrix(A_, bcs=bcs); A.assemble(); g = np.zeros(len(b)); [q.set(g) for q in bcs]; g = g if k == 0 else 0*g; full = assemble_matrix(A_); full.assemble(); b -= (full*PETSc.Vec().createWithArray(g)).array; b[fixed] = g[fixed]; ks.setOperators(A); y = A.createVecRight(); ks.solve(PETSc.Vec().createWithArray(b), y); u.x.array[:] += y.array
    else: raise RuntimeError(f"no convergence at {U}")
    ep = new; ps.append(float(f[inner].sum()/H))
col = 2/math.sqrt(3)*sy*math.log(2)
# b) heat, then stress
Q = fem.functionspace(m, ("Lagrange", 2)); t, w = ufl.TrialFunction(Q), ufl.TestFunction(Q); T = LinearProblem(ufl.dot(ufl.grad(t), ufl.grad(w))*r*ufl.dx, fem.Constant(m, 0.)*w*r*ufl.dx, bcs=[fem.dirichletbc(np.float64(g), fem.locate_dofs_geometrical(Q, lambda x, R=R: np.isclose(x[0], R)), Q) for R, g in ((1, dT), (2, 0.))], petsc_options_prefix="heat", petsc_options=dict(ksp_type="preonly", pc_type="lu")).solve()
la, mu = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu); sig = lambda w, th: (lambda e: ufl.as_vector([la*(e[0]+e[1]+e[2])+2*mu*e[i]-(3*la+2*mu)*al*th for i in range(3)]+[mu*e[3]]))(eps(w)); F = ufl.inner(sig(a, 0*T), eps(v))*r*dx-ufl.inner((3*la+2*mu)*al*T*ufl.as_vector([1, 1, 1, 0]), eps(v))*r*dx; uT = LinearProblem(ufl.lhs(F), ufl.rhs(F), bcs=flat, petsc_options_prefix="thermal", petsc_options=dict(ksp_type="preonly", pc_type="lu")).solve()
C = fem.functionspace(m, ("DG", 2)); hoop = fem.Function(C); hoop.interpolate(fem.Expression(sig(uT, T)[1], C.element.interpolation_points)); X = C.tabulate_dof_coordinates(); i = np.where(np.isclose(X[:, 1], 0))[0]; i = i[np.argsort(X[i, 0])]; R, h_ = X[i, 0], hoop.x.array[i]; q = E*al*dT/(2*(1-nu)*math.log(2)); exact = lambda g: q*(1-np.log(2/g)-1/3*(1+4/g**2)*np.log(2))
d = dict(collapse=max(ps), collapse_exact=col, collapse_error=ps[-1]/col-1, hoop_inside=float(h_[0]), hoop_outside=float(h_[-1]), thermal_max_error=float(max(abs(h_[j]/exact(R[j])-1) for j in (0, -1))), r=R.tolist(), hoop=h_.tolist(), u=[0.]+us.tolist(), p=[0.]+ps, unknowns=len(u.x.array), wall=time.time()-t0); json.dump(d, open(f"tube_{n}.json", "w")); print("RESULT", {a: b for a, b in d.items() if not isinstance(b, list)})
