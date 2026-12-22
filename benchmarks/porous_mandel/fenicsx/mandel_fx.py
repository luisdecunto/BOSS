"""FEniCSx: Mandel's problem with displacement (quadratic) and pressure (linear). python mandel_fx.py CELLS SUBSTEPS
The plate moves as a whole: two solutions per step (plate held, plate moved by 1) are combined so that the force is right."""
import json, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix, create_vector
from mpi4py import MPI
from petsc4py import PETSc
from mandel import *
n, ns = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); m = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.quadrilateral); m.geometry.x[:, 0] = 1-(1-m.geometry.x[:, 0])**1.6; c = m.basix_cell(); EL = basix.ufl.element; W = fem.functionspace(m, basix.ufl.mixed_element([EL("Lagrange", c, 2, shape=(2,)), EL("Lagrange", c, 1)])); (u, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W); w0 = fem.Function(W); u0, p0 = ufl.split(w0); dt = fem.Constant(m, 1.); e = lambda a: ufl.sym(ufl.grad(a)); sg = lambda a: 2*G*e(a)+LA*ufl.div(a)*ufl.Identity(2)
a = ufl.inner(sg(u), e(v))*ufl.dx-p*ufl.div(v)*ufl.dx-q*ufl.div(u-u0)*ufl.dx-dt*KAPPA*ufl.dot(ufl.grad(p), ufl.grad(q))*ufl.dx; A_, L_ = fem.form(ufl.lhs(a)), fem.form(ufl.rhs(a)); full = fem.form(ufl.lhs(a))
def bc(sub, side, val): V, _ = sub.collapse(); f = fem.Function(V); f.x.array[:] = val; return fem.dirichletbc(f, fem.locate_dofs_geometrical((sub, V), side), sub)
at = lambda k, s: (lambda x: np.isclose(x[k], s)); fixed = [bc(W.sub(0).sub(0), at(0, 0), 0.), bc(W.sub(0).sub(1), at(1, 0), 0.), bc(W.sub(1), at(0, 1), 0.)]; hold, move = fixed+[bc(W.sub(0).sub(1), at(1, 1), 0.)], fixed+[bc(W.sub(0).sub(1), at(1, 1), 1.)]
Vy, my = W.sub(0).sub(1).collapse(); top = np.ravel(my)[np.where(np.isclose(Vy.tabulate_dof_coordinates()[:, 1], 1))[0]]; Qp, mp = W.sub(1).collapse(); Xp = Qp.tabulate_dof_coordinates(); line = np.where(np.isclose(Xp[:, 1], 0))[0]; line = line[np.argsort(Xp[line, 0])]; dp = np.ravel(mp)[line]
T = steps(ns); mid, pl, tt, prof, last = [], [], [], {}, None
def system(h):                                               # factorise once per step size
    dt.value = h; A = assemble_matrix(A_, bcs=hold); A.assemble(); B = assemble_matrix(full); B.assemble(); k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); return k, B
def solve(k, bcs, load):
    b = fem.assemble_vector(L_) if load else fem.Function(W).x; arr = b.array.copy() if load else np.zeros(len(w0.x.array)); g = fem.Function(W); [bc_.set(g.x.array) for bc_ in bcs]; r = PETSc.Vec().createWithArray(arr); y = r.duplicate(); tmp = r.duplicate(); B.mult(PETSc.Vec().createWithArray(g.x.array), tmp); r.axpy(-1, tmp); ra = r.array.copy()
    for bc_ in bcs: i, _n = bc_.dof_indices(); ra[i] = 0
    r.array[:] = ra; k.solve(r, y); return y.array.copy()+g.x.array, arr
for s, h in zip(T[1:], np.diff(T)):
    k, B = system(h); x0, l0 = solve(k, hold, True); x1, _ = solve(k, move, False); f = lambda x, l: (B*PETSc.Vec().createWithArray(x)).array[top].sum()-l[top].sum(); U = (-FORCE-f(x0, l0))/f(x1, 0*l0); w0.x.array[:] = x0+U*x1; mid.append(float(w0.x.array[dp[0]])); pl.append(float(U)); tt.append(s)
    for z in SHOW:
        if abs(s-z) < 1e-12: prof[z] = (Xp[line, 0].copy(), w0.x.array[dp].copy())
r = dict(unknowns=int(len(w0.x.array)), steps=len(tt), wall=time.time()-t0, **evaluate(tt, mid, pl, prof)); json.dump(r, open(f"mandel_{n}.json", "w")); print("RESULT", {a: b for a, b in r.items() if not isinstance(b, (list, dict))})
