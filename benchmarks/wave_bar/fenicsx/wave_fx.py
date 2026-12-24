"""FEniCSx, axisymmetric, the same cells and time steps as in the other tools (HHT scheme, damping .05 of the highest frequencies). python wave_fx.py [CELLS_ALONG]"""
import sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from wave import *
t0 = time.time(); n = int(sys.argv[1]) if len(sys.argv) > 1 else 80; dt, a = T/n, .05; b, g = (1+a)**2/4, .5+a; m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [R, L]], [1, n], mesh.CellType.quadrilateral); W = fem.functionspace(m, ("Lagrange", 2, (2,))); r = ufl.SpatialCoordinate(m)[0]; u, w = ufl.TrialFunction(W), ufl.TestFunction(W)
eps = lambda v: ufl.as_matrix([[v[0].dx(0), .5*(v[0].dx(1)+v[1].dx(0)), 0], [.5*(v[0].dx(1)+v[1].dx(0)), v[1].dx(1), 0], [0, 0, v[0]/r]]); k = lambda p, q: E*ufl.inner(eps(p), eps(q))*r*ufl.dx; M = lambda p, q: RHO*ufl.inner(p, q)*r*ufl.dx
U, Vv, Ac, P = (fem.Function(W) for _ in range(4)); foot = fem.locate_dofs_geometrical(W, lambda x: x[1] < 1e-12); Y, _ = W.sub(0).collapse(); axis = fem.locate_dofs_geometrical((W.sub(0), Y), lambda x: x[0] < 1e-12); push = fem.Function(W); z = fem.Function(Y); bcs = [fem.dirichletbc(push, foot), fem.dirichletbc(z, axis, W.sub(0))]
lhs = fem.form((1/(b*dt*dt))*M(u, w)+(1-a)*k(u, w)); rhs = fem.form((1/(b*dt*dt))*M(P, w)-a*k(U, w)); A = petsc.assemble_matrix(lhs, bcs=bcs); A.assemble(); ks = PETSc.KSP().create(); ks.setOperators(A); ks.setType("preonly"); ks.getPC().setType("lu")          # equation at 1-a of the step: M a1 + (1-a) K u1 + a K u0 = 0
X = W.tabulate_dof_coordinates(); end = 2*int(np.argmin(np.hypot(X[:, 0], X[:, 1]-L)))+1; ts, us = [0.], [0.]
for i in range(1, int(round(END/dt))+1):
    P.x.array[:] = U.x.array+dt*Vv.x.array+dt*dt*(.5-b)*Ac.x.array; push.x.array[1::2] = V*i*dt; q = petsc.assemble_vector(rhs); petsc.apply_lifting(q, [lhs], [bcs]); petsc.set_bc(q, bcs); new = q.duplicate(); ks.solve(q, new); u1 = new.array.copy()
    a1 = (u1-P.x.array)/(b*dt*dt); Vv.x.array[:] += dt*((1-g)*Ac.x.array+g*a1); Ac.x.array[:] = a1; U.x.array[:] = u1; ts.append(i*dt); us.append(float(u1[end]))
judge("wave", ts, us, unknowns=len(u1), wall=time.time()-t0)
