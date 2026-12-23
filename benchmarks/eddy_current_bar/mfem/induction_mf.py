"""MFEM (PyMFEM): endless bar in a uniform alternating field along the bar. Unknown is the magnetic field H itself in the cross-section (the FEniCSx version uses the vector potential):
div(grad H / sigma) = i w mu H, H given at the surface; the current is the slope of H. python induction_mf.py DEGREE FREQUENCY ..."""
import json, sys, time
import numpy as np, scipy.sparse as sp, mfem.ser as mf
from scipy.sparse.linalg import splu
from scipy.special import iv
t0 = time.time(); MU, SIG, R, HS, LONG = 4e-7*np.pi, 4e6, .02, 1e5, .01; p = int(sys.argv[1]); out = []
for f in map(float, sys.argv[2:]):
    M = mf.Mesh(f"bar_{f:g}.msh", 1, 1); V = mf.FiniteElementSpace(M, mf.H1_FECollection(p, 2)); one = mf.ConstantCoefficient(1.)
    def mat(I): a = mf.BilinearForm(V); a.AddDomainIntegrator(I); a.Assemble(); a.Finalize(); s = a.SpMat(); return sp.csr_matrix((s.GetDataArray().copy(), s.GetJArray().copy(), s.GetIArray().copy()), shape=(s.Height(), s.Width()))
    K, B = mat(mf.DiffusionIntegrator(one)), mat(mf.MassIntegrator(one)); e = mf.intArray(); V.GetEssentialTrueDofs(mf.intArray([1, 0]), e); D = np.array(e.ToList()); w = 2*np.pi*f; A = (K/SIG+1j*w*MU*B).tocsr(); n = A.shape[0]; free = np.setdiff1d(np.arange(n), D); H = np.zeros(n, complex); H[D] = HS; H[free] = splu(A[free][:, free].tocsc()).solve(-(A[free][:, D]@H[D]))
    P = 4*LONG*.5/SIG*float((H.conj()@(K@H)).real); k = (1+1j)*np.sqrt(w*MU*SIG/2); ex = 2*np.pi*R*.5*HS**2*(k*iv(1, k*R)/(SIG*iv(0, k*R))).real*LONG; g = mf.GridFunction(V); mid = int(np.argmin([np.hypot(*M.GetVertexArray(i)[:2]) for i in range(M.GetNV())])); h0, h1 = abs(H[mid]), abs(HS/iv(0, k*R)); out.append(dict(frequency=f, unknowns=n, power_W=P, power_exact_W=float(ex), error=float(P/ex-1), middle=float(h0), middle_exact=float(h1))); print("RESULT", out[-1])
json.dump(dict(rows=out, worst=max(abs(q["error"]) for q in out), wall=time.time()-t0), open("induction.json", "w"), indent=1)
