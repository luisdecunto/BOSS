"""FEniCSx: matrices for displacement and temperature, quadratic squares. python ring_fx.py CELLS_THROUGH_THE_THICKNESS"""
import sys, time
import basix.ufl, ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from ring import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; rows = []
for x in XS:
    t0 = time.time(); b = thickness(x); m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [ASPECT*b, b]], [16*n, n], mesh.CellType.quadrilateral); V, Q = fem.functionspace(m, ("Lagrange", 2, (2,))), fem.functionspace(m, ("Lagrange", 2)); u, v, T, q = ufl.TrialFunction(V), ufl.TestFunction(V), ufl.TrialFunction(Q), ufl.TestFunction(Q); e = lambda w: ufl.sym(ufl.grad(w)); dx = ufl.dx; mat = lambda f: fem.assemble_matrix(fem.form(f)).to_scipy().tocsc()
    S = mat(EY/(1-NU**2)*((1-NU)*ufl.inner(e(u), e(v))+NU*ufl.div(u)*ufl.div(v))*dx); X = V.tabulate_dof_coordinates()[:, 0]; free = np.flatnonzero(np.repeat((X > 1e-9*b)&(X < ASPECT*b*(1-1e-9)), 2)); p = EY*AL/(1-NU)
    G = sp.lil_matrix((S.shape[0], Q.dofmap.index_map.size_global)); G[0::2], G[1::2] = mat(p*T*q.dx(0)*dx), mat(p*T*q.dx(1)*dx); G = G.tocsc()
    d, w, z, t = ring(mat(RHO*ufl.dot(u, v)*dx), S, G, mat(ufl.dot(ufl.grad(T), ufl.grad(q))*dx), mat(T*q*dx), free); rows.append((x, b, d, w, S.shape[0]+len(t), time.time()-t0))
    if x == 2.225: f = np.zeros(S.shape[0], complex); f[free] = z; np.savez("fields.npz", x=V.tabulate_dof_coordinates()[:, :2]/b, u=f.reshape(-1, 2), T=t, w=w)
store(rows)
