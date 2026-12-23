"""MFEM (PyMFEM): the same tank without air. Water without friction (potential flow), the mesh follows the full, nonlinear surface; elements of high order, Runge-Kutta steps. python slosh.py CELLS DEGREE STEP"""
import json, sys, time
import numpy as np, scipy.sparse as sp, mfem.ser as mf
from scipy.optimize import curve_fit
from scipy.sparse.linalg import splu
t0 = time.time(); n, p, dt = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); H, A, G, END = .5, .02, 9.81, 5.
M = mf.Mesh.MakeCartesian2D(n, max(1, n//2), mf.Element.QUADRILATERAL, True, 1., 1.); M.SetCurvature(p, False, 2, mf.Ordering.byNODES); V = mf.FiniteElementSpace(M, mf.H1_FECollection(p, 2)); N = V.GetVSize(); nodes = M.GetNodes(); q0 = nodes.GetDataArray().copy(); assert len(q0) == 2*N; x, s = q0[:N], q0[N:]          # s: 0 at the floor, 1 at the surface
top = np.where(s > 1-1e-12)[0]; top = top[np.argsort(x[top])]; X = x[top]; low = np.setdiff1d(np.arange(N), top); at = np.searchsorted(X, x-1e-9); one = mf.ConstantCoefficient(1.)
L = mf.Mesh.MakeCartesian1D(n, 1.); Q = mf.FiniteElementSpace(L, mf.H1_FECollection(p, 1)); csr = lambda a: sp.csr_matrix((a.GetDataArray().copy(), a.GetJArray().copy(), a.GetIArray().copy()), shape=(a.Height(), a.Width()))
def form(W, I): a = mf.BilinearForm(W); a.AddDomainIntegrator(I); a.Assemble(); a.Finalize(); return csr(a.SpMat())
class Place(mf.PyCoefficient):
    def EvalValue(s, x): return x[0]
g = mf.GridFunction(Q); c = Place(); g.ProjectCoefficient(c); o = np.argsort(g.GetDataArray()); mass = form(Q, mf.MassIntegrator(one))[o][:, o].tocsc(); slope = form(Q, mf.DerivativeIntegrator(one, 0))[o][:, o]; Mi = splu(mass); d = lambda f: Mi.solve(slope@f)          # along the surface: mass matrix and derivative
def rates(eta, phi):                                        # surface height and potential at the surface -> how fast they change (Zakharov's equations)
    nodes.GetDataArray()[N:] = s*eta[at]; K = form(V, mf.DiffusionIntegrator(one)); f = np.zeros(N); f[top] = phi; f[low] = splu(K[low][:, low].tocsc()).solve(-(K[low][:, top]@phi)); et = Mi.solve((K@f)[top]); ex, px = d(eta), d(phi); energy = .5*f@(K@f)+.5*G*((eta-H)@(mass@(eta-H))); return et, -G*(eta-H)-.5*px**2+.5*(et+ex*px)**2/(1+ex**2), energy
eta, phi, t, h, E, S = H+A*np.cos(np.pi*X), 0*X, [], [], [], []
for i in range(int(round(END/dt))+1):
    a = rates(eta, phi); t.append(i*dt); h.append(eta[0]); E.append(a[2]); S.append(eta.copy()); b = rates(eta+dt/2*a[0], phi+dt/2*a[1]); c_ = rates(eta+dt/2*b[0], phi+dt/2*b[1]); e = rates(eta+dt*c_[0], phi+dt*c_[1]); eta, phi = (u+dt/6*(a[j]+2*b[j]+2*c_[j]+e[j]) for j, u in ((0, eta), (1, phi)))
t, h = np.array(t), np.array(h); w = np.sqrt(G*np.pi*np.tanh(np.pi*H)); q, _ = curve_fit(lambda t, a, w, z, p, c: a*np.exp(-z*t)*np.cos(w*t+p)+c, t, h, [A, w, 0, 0, H])
r = dict(cells=n*max(1, n//2), degree=p, unknowns=N, period=2*np.pi/q[1], period_theory=2*np.pi/w, error=w/q[1]-1, damping_per_s=q[2], energy_change=float(max(E)/min(E)-1), volume_change=float(np.ones(len(X))@(mass@S[-1])/H-1), wall=time.time()-t0, t=t.tolist(), h=h.tolist()); json.dump(r, open("slosh.json", "w"), default=float); print("RESULT", {k: v for k, v in r.items() if k not in "th"}); np.savez("fields_slosh.npz", x=X, s=S, t=t)
