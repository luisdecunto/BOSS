"""FEniCSx: displacement and potential together, quadratic quadrilaterals. python piezo_fx.py CELLS_THROUGH_HALF"""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from piezo import *
t0 = time.time(); m_ = int(sys.argv[1]) if len(sys.argv) > 1 else 2; nx, ny = 100*m_, 2*m_; m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, 1]], [nx, ny], mesh.CellType.quadrilateral); m.geometry.x[:, 0] *= L; m.geometry.x[:, 1] *= H
V = fem.functionspace(m, basix.ufl.element("Lagrange", "quadrilateral", 2, shape=(3,))); w, t = ufl.TrialFunction(V), ufl.TestFunction(V); x = ufl.SpatialCoordinate(m); p = ufl.conditional(ufl.lt(x[1], H/2), 1., -1.); S0 = 1e5         # potential in units of S0 volts
def parts(w): e = ufl.sym(ufl.grad(ufl.as_vector((w[0], w[1])))); return e, -S0*ufl.grad(w[2])
e, E = parts(w); d, F = parts(t); s = EY/(1-NU**2)*((1-NU)*e+NU*ufl.tr(e)*ufl.Identity(2))-p*E31*E[1]*ufl.as_matrix(((1, 0), (0, 0))); D = ufl.as_vector((EPS*E[0], EPS*E[1]+p*E31*e[0, 0]))
form = fem.form((ufl.inner(s, d)-ufl.dot(D, F))*ufl.dx); K = petsc.assemble_matrix(form); K.assemble(); P = V.sub(0).collapse(); X = P[0].tabulate_dof_coordinates()
dof = lambda i, f: (lambda c: np.ravel(c[1])[np.flatnonzero(f(c[0].tabulate_dof_coordinates()))])(V.sub(i).collapse()); near = lambda a, b: np.abs(a-b) < 1e-7
clamp = np.r_[dof(0, lambda x: near(x[:, 0], 0)), dof(1, lambda x: near(x[:, 0], 0)&near(x[:, 1], H/2))]; ground = dof(2, lambda x: near(x[:, 1], 0)); tip = dof(1, lambda x: near(x[:, 0], L)&near(x[:, 1], H/2))
def electrodes(n): return [dof(2, lambda x: near(x[:, 1], H)&(x[:, 0] > a-1e-7)&(x[:, 0] < b+1e-7)) for a, b in spans(n)]
def run(n, load):
    """solutions for each load in the list: ('v', i) 1 volt on electrode i, ('lift',) tip up. Returns solution and charges."""
    el = electrodes(n); lift = any(l[0] == "lift" for l in load); fixed = np.unique(np.r_[clamp, ground, np.concatenate(el), tip if lift else np.array([], int)]).astype("i4"); A = K.copy(); A.zeroRowsColumns(fixed, 1.); ks = PETSc.KSP().create(); ks.setOperators(A); ks.setType("preonly"); ks.getPC().setType("lu"); ks.getPC().setFactorSolverType("mumps"); out = []
    for l in load:
        g = K.createVecRight(); g.set(0)
        if l[0] == "v": g.array[el[l[1]]] = 1/S0
        else: g.array[tip] = LIFT
        b = -(K*g); b.array[fixed] = g.array[fixed]; z = b.duplicate(); ks.solve(b, z); r = K*z; out.append((z.array.copy(), -np.array([r.array[q].sum() for q in el])/S0))
    return out
z, _ = run(1, [("v", 0)])[0]; up = abs(z[tip][0])
def sensor(n): R = run(n, [("lift",)]+[("v", i) for i in range(n)]); v = floating(R[0][1], np.array([r[1] for r in R[1:]]).T); return v, R[0][0]+sum(a*r[0] for a, r in zip(v, R[1:]))
v1, v5 = sensor(1), sensor(NE); store(up, abs(v1[0][0]), np.abs(v5[0]), len(z), time.time()-t0); q = v5[1].reshape(-1, 3); np.savez("fields.npz", x=V.tabulate_dof_coordinates()[:, :2], actuator=z.reshape(-1, 3), sensor=q)
