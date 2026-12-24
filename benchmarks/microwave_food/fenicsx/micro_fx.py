"""FEniCSx: matrices from UFL, quadratic triangles with curved edges; waves first, then the temperature. python micro_fx.py"""
import time
import numpy as np, scipy.sparse.linalg as sl, ufl
from dolfinx import fem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from micro import *
out, keep = {}, {}
for name, a in RADII.items():
    t0 = time.time(); D = gio.read_from_msh(f"{name}.msh", MPI.COMM_WORLD, 0, 2); m = D.mesh; V = fem.functionspace(m, ("Lagrange", 2)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); dx, ds, dS = ufl.Measure("dx", m, subdomain_data=D.cell_tags), ufl.Measure("ds", m), ufl.Measure("dS", m, subdomain_data=D.facet_tags); X = ufl.SpatialCoordinate(m); r = ufl.sqrt(ufl.dot(X, X)); s = ufl.as_vector((-X[1], X[0]))/r
    M = lambda f: fem.assemble_matrix(fem.form(f)).to_scipy().tocsc(); b = lambda f: fem.assemble_vector(fem.form(f)).array.copy(); ds_ = lambda w: ufl.dot(ufl.grad(w), s); al, be = absorb(outer(a)); c, z = ufl.cos(K0*X[0]), -ufl.sin(K0*X[0])          # incoming wave c + i z
    A = M(ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx)-K0**2*(M(u*v*dx(2)+0*u*v*dx(1))+ER*M(u*v*dx(1)+0*u*v*dx(2)))-al*M(u*v*ds)+be*M(ds_(u)*ds_(v)*ds)
    n = X/r; g = (b(ufl.dot(ufl.grad(c), n)*v*ds)+1j*b(ufl.dot(ufl.grad(z), n)*v*ds))-al*(b(c*v*ds)+1j*b(z*v*ds))+be*(b(ds_(c)*ds_(v)*ds)+1j*b(ds_(z)*ds_(v)*ds)); E = E0*sl.splu(A).solve(g)
    er, ei = fem.Function(V), fem.Function(V); er.x.array[:], ei.x.array[:] = E.real, E.imag; q = W*EPS0*(-ER.imag)*(er**2+ei**2)/2; P = fem.assemble_scalar(fem.form(q*dx(1)))
    food = fem.locate_dofs_topological(V, 2, D.cell_tags.find(1)); K = M(KT*ufl.dot(ufl.grad(u), ufl.grad(v))*dx(1)+HT*ufl.avg(u)*ufl.avg(v)*dS(3)); T = np.zeros(len(E)); T[food] = sl.splu(K[food][:, food]).solve(b(q*v*dx(1))[food]); p = V.tabulate_dof_coordinates()
    out[name] = judge(name, p[food, 0], p[food, 1], E[food], T[food], P, len(E), time.time()-t0); keep.update({name+"_x": p[:, :2], name+"_E": E, name+"_T": T, name+"_t": V.dofmap.list.copy()})
store(out); np.savez("fields.npz", **keep)
