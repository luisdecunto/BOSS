"""MFEM (PyMFEM): the front in time, from a flat start until its speed settles. Diffusion and flow implicit, reaction explicit, second order (SBDF2). The box moves with the front. python front_mf.py"""
import time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, mfem.ser as mf
from front import *
t0 = time.time(); keep = {}
class Radius(mf.PyCoefficient):
    def EvalValue(s, x): return x[1]
class Place(mf.PyCoefficient):
    def EvalValue(s, x): return x[0]
class Along(mf.VectorPyCoefficient):                        # speed along the tube times r; form 0: 1, form 1: parabola with mean 1
    def __init__(s, A): super().__init__(2); s.A = A
    def EvalValue(s, x): return [x[1]*2*(1-x[1]**2/s.A**2) if s.A else x[1], 0.]
def run(A, E, nr, nz, dt, end, name=None):
    H = box(A, E); M = mf.Mesh.MakeCartesian2D(nz, nr, mf.Element.QUADRILATERAL, True, 2*H, A); V = mf.FiniteElementSpace(M, mf.H1_FECollection(2, 2)); r = Radius()
    def mat(I): a = mf.BilinearForm(V); a.AddDomainIntegrator(I); a.Assemble(); a.Finalize(); s = a.SpMat(); return sp.csr_matrix((s.GetDataArray().copy(), s.GetJArray().copy(), s.GetIArray().copy()), shape=(s.Height(), s.Width()))
    coef = [r, Along(0), Along(A)]; m, k, c1, cu = mat(mf.MassIntegrator(r)), mat(mf.DiffusionIntegrator(r)), mat(mf.ConvectionIntegrator(coef[1])), mat(mf.ConvectionIntegrator(coef[2])); X = np.empty((V.GetVSize(), 2)); g = mf.GridFunction(V)
    for i, q in enumerate((Place(), r)): g.ProjectCoefficient(q); X[:, i] = g.GetDataArray()
    z = X[:, 0]-H; f = np.where(np.abs(np.abs(z)-H) > 1e-9)[0]; C = 1/(1+np.exp(np.clip(z, -500, 500))); C[z < -H+1e-9], C[z > H-1e-9] = 1, 0; R = lambda C: 2*C*C*(1-C); area = np.ones(len(C))@m@np.ones(len(C))/(2*H); made = lambda C: np.ones(len(C))@(m@R(C))/area; w = E+made(C); old, Ro = C.copy(), R(C); amount = np.ones(len(C))@m; M0 = amount@C; T, S, lu, wl = [0.], [w], None, None; n = int(round(end/dt)); each = int(round(1/dt))
    for i in range(1, n+1):
        if (i-1) % each == 0:                               # once per unit of time the box takes the speed of the front, plus a little to bring the front back to the middle
            wf = E+made(C)+.2*(amount@C-M0)/area
            if wl is None or abs(wf-wl) > 1e-7: wl = wf; K = m*(1.5/dt)+k+cu*E-c1*wl; lu = sl.splu(K[f][:, f].tocsc()); edge = K[f][:, np.setdiff1d(np.arange(len(C)), f)]@C[np.setdiff1d(np.arange(len(C)), f)]
        Rn = R(C); b = m@((2*C-.5*old)/dt+2*Rn-Ro); old, Ro = C, Rn; C = C.copy(); C[f] = lu.solve(b[f]-edge); T.append(i*dt); S.append(E+made(C))
        if name and i % (each//2) == 0 and i <= 40*each: keep.setdefault(name, []).append(C.astype("f4")); keep.setdefault(name+"_w", []).append(wl)
    if name: keep[name+"_x"] = np.c_[z, X[:, 1]]
    assert abs(S[-1]-S[-2*each]) < 2e-3*(S[-1]-E), ("not settled", S[-1], S[-2*each]); return S[-1], len(C), dict(t=T[::each//4], front=S[::each//4])
still, _, _ = run(1., 0., 2, 120, .02, 10); A, E = NARROW; thin, _, _ = run(A, E, 3, 200, .005, 20); out = dict(still=still, narrow=thin-E, narrow_exact=float(mixing(A, E)), history={}); print(out, round(time.time()-t0), "s", flush=True)
for A, E in SAME: v, n, h = run(A, E, 22, round(2*box(A, E)/.6), .02, 60, f"C{E:g}"); out[f"front_{A:g}_{E:g}"] = v; out["history"][f"{E:g}"] = h; print(A, E, v, round(time.time()-t0), "s", flush=True)
np.savez_compressed("fields_front.npz", **{k: np.array(v) for k, v in keep.items()}); save(dict(out, unknowns=n, wall=time.time()-t0))
