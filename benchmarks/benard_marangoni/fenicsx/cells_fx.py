"""FEniCSx: speed quadratic, pressure linear, temperature quadratic on squares; the start of the flow is an eigenvalue. python cells_fx.py CELLS_OVER_THE_DEPTH"""
import sys, time
import basix.ufl, numpy as np, scipy.sparse.linalg as sl, ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from cells import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; t0 = time.time(); rows, keep = [], {}; Q = "quadrilateral"
for R in SHARES:
    for a in waves(R):
        m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [np.pi/a, 1]], [int(1.5*n), n], mesh.CellType.quadrilateral); x = m.geometry.x; x[:, 1] = .5+.5*np.sin(np.pi*(x[:, 1]-.5))                  # finer at the top and the bottom
        W = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", Q, 2, shape=(2,)), basix.ufl.element("Lagrange", Q, 1), basix.ufl.element("Lagrange", Q, 2)])); (u, p, T), (v, q, s) = ufl.TrialFunctions(W), ufl.TestFunctions(W); g, dx = ufl.grad, ufl.dx
        m.topology.create_connectivity(1, 2); top = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[1], 1)); ds = ufl.Measure("ds", m, subdomain_data=mesh.meshtags(m, 1, np.sort(top), 1)); mat = lambda f: fem.assemble_matrix(fem.form(f)).to_scipy().tocsc(); zero = 1e-300*(ufl.inner(u, v)+p*q+T*s)*dx
        slow = mat(ufl.inner(g(u), g(v))*dx-p*ufl.div(v)*dx-q*ufl.div(u)*dx+ufl.dot(g(T), g(s))*dx-u[1]*s*dx+zero); lift = mat(T*v[1]*dx+zero); pull = mat(-T.dx(0)*v[0]*ds(1)+zero)                      # slow x = R lift x + M pull x
        def dofs(sub, f): V, k = sub.collapse(); return np.ravel(k)[f(V.tabulate_dof_coordinates().T)]
        S = W.sub(0); side = lambda x: np.isclose(x[0], 0)|np.isclose(x[0], np.pi/a); bot = lambda x: np.isclose(x[1], 0); fix = np.unique(np.r_[dofs(S.sub(0), lambda x: side(x)|bot(x)), dofs(S.sub(1), lambda x: bot(x)|np.isclose(x[1], 1)), dofs(W.sub(2), bot), dofs(W.sub(1), lambda x: bot(x)&np.isclose(x[0], 0))]); i = np.setdiff1d(np.arange(slow.shape[0]), fix)
        A, B = (slow-R*lift, pull) if R < 660 else (slow, lift); A, B = A[i][:, i], B[i][:, i]; lu = sl.splu(A.tocsc()); val, vec = sl.eigs(sl.LinearOperator(A.shape, lambda z: lu.solve(B@z), dtype=float), k=4, which="LR", v0=np.ones(len(i))); j = np.argmax(val.real); rows.append((R, a, 1/val[j].real))
    z = np.zeros(slow.shape[0]); z[i] = vec[:, j].real; f = fem.Function(W); f.x.array[:] = z; V = fem.functionspace(m, ("Lagrange", 2)); I = V.element.interpolation_points; out = []
    for e in (f[0], f[1], f[3]): h = fem.Function(V); h.interpolate(fem.Expression(e, I)); out.append(h.x.array.copy())
    keep[f"x_{R:g}"], keep[f"f_{R:g}"] = V.tabulate_dof_coordinates()[:, :2], np.array(out)
store(rows, len(z), time.time()-t0); np.savez("fields.npz", **keep)
