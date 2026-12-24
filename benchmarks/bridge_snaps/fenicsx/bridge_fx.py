"""FEniCSx: bridge (large deflection, plane stress) and electric field in the gap, solved together on a mesh that follows the bridge. python bridge_fx.py"""
import basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from bridge import *
t0 = time.time(); runs = {}; el = basix.ufl.element
for k, c in CASES.items():
    X, Y = grid(c); nx, ny = len(X)-1, len(Y)-1; m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [nx, ny]], [nx, ny], mesh.CellType.quadrilateral); g = m.geometry.x; g[:, 0], g[:, 1] = np.interp(g[:, 0], range(nx+1), X), np.interp(g[:, 1], range(ny+1), Y); mid = mesh.compute_midpoints(m, 2, np.arange(nx*ny, dtype="i4"))[:, 1]; dx = ufl.Measure("dx", m, subdomain_data=mesh.meshtags(m, 2, np.arange(nx*ny, dtype="i4"), np.where(mid > 0, 1, 2).astype("i4"))); W = fem.functionspace(m, basix.ufl.mixed_element([el("Lagrange", "quadrilateral", 2, shape=(2,)), el("Lagrange", "quadrilateral", 2)])); w = fem.Function(W); u, f = ufl.split(w); tw, dw = ufl.TestFunction(W), ufl.TrialFunction(W); v, _ = ufl.split(tw); I = ufl.Identity(2); F = I+ufl.grad(u); E = (F.T*F-I)/2; mu, la = c["E"]/2/(1+NU[k]), c["E"]*NU[k]/(1-NU[k]**2); G = ufl.inv(F).T*ufl.grad(f)
    P = [ufl.derivative((la/2*ufl.tr(E)**2+mu*ufl.inner(E, E)+c["pre"]*E[0, 0])*dx(1), w, tw), ufl.derivative(ufl.det(F)*ufl.dot(G, G)/2*dx(2), w, tw), ufl.inner(ufl.grad(u), ufl.grad(v))*dx(2)]; R = [fem.form(q) for q in P]; J = [fem.form(ufl.derivative(q, w, dw)) for q in P]; n = W.dofmap.index_map.size_global; S, mu_ = W.sub(0).collapse(); T, mf = W.sub(1).collapse(); mu_, mf = np.ravel(mu_).reshape(-1, 2), np.ravel(mf); x, xf = S.tabulate_dof_coordinates()[:, :2], T.tabulate_dof_coordinates()[:, :2]; part = np.ones(n, int); part[mu_] = np.where(x[:, 1] > -1e-9, 0, 2)[:, None]; Z = c["L"]/2; bot, left, right = x[:, 1] < -c["d"]+1e-9, x[:, 0] < 1e-9, x[:, 0] > Z-1e-6; pad = (xf[:, 1] < -c["d"]+1e-9) & (xf[:, 0] > c["pad"][0]*c["L"]-1e-6); wire = xf[:, 1] > -1e-9
    fixed = np.unique(np.r_[mu_[bot].ravel(), mu_[left | right, 0], mu_[left & (x[:, 1] > -1e-9), 1], mf[pad | wire]]); y0 = np.zeros(n); y0[mf] = np.clip(1+xf[:, 1]/c["d"], 0, 1); y0[mf[pad]] = 0; y0[mf[wire]] = 1; middle = mu_[np.argmin(np.hypot(x[:, 0]-Z, x[:, 1])), 1]
    def assemble(y):
        w.x.array[:] = y; o = [petsc.assemble_vector(q).array.copy() for q in R]
        for q in J: M = petsc.assemble_matrix(q); M.assemble(); o.append(sp.csr_matrix(M.getValuesCSR()[::-1], shape=(n, n))); M.destroy()
        return o
    runs[k] = pull(c, n, part, fixed, middle, y0, assemble); print(k, "%.0f s" % (time.time()-t0), flush=True); o = np.lexsort((xf[:, 0].round(6), xf[:, 1].round(6))); pts = np.array([mu_[np.argmin(np.hypot(*(x-q).T))] for q in xf[o]]); np.savez_compressed(f"fields_{k}.npz", x=xf[o], a=[h[0] for h in runs[k]], q=[h[1] for h in runs[k]], u=np.array([h[2][pts] for h in runs[k]]).astype("f4"), f=np.array([h[2][mf[o]] for h in runs[k]]).astype("f4"))
judge(runs, n, time.time()-t0)
