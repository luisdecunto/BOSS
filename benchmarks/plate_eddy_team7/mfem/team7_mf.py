"""MFEM (PyMFEM): bricks, edge elements of second order. python team7_mf.py matrices, then python team7.py solve (needs PETSc and MUMPS, we take them from the FEniCSx environment), then python team7_mf.py read"""
import scipy.sparse as sp, mfem.ser as mf
from team7 import *
t0 = time.time(); n = [len(q)-1 for q in (X, Y, Z)]; m = mf.Mesh.MakeCartesian3D(*n, mf.Element.HEXAHEDRON, *map(float, n)); v = mf.Vector(); m.GetVertices(v); w = v.GetDataArray(); N = m.GetNV()
for i, q in enumerate((X, Y, Z)): w[i*N:(i+1)*N] = np.interp(w[i*N:(i+1)*N], np.arange(len(q)), q)
m.SetVertices(v); W = w.reshape(3, N).T.copy(); c = np.array([W[m.GetElementVertices(e)].mean(0) for e in range(m.GetNE())]); [m.SetAttribute(e, 2 if i else 1) for e, i in enumerate(plate(*c.T))]; m.SetAttributes(); V = mf.FiniteElementSpace(m, mf.ND_FECollection(2, 3))
if sys.argv[1] == "matrices":
    def mat(I): a = mf.BilinearForm(V); a.AddDomainIntegrator(I); a.Assemble(); a.Finalize(); s = a.SpMat(); return sp.csr_matrix((s.GetDataArray().copy(), s.GetJArray().copy(), s.GetIArray().copy()), shape=(s.Height(), s.Width()))
    class Coil(mf.VectorPyCoefficient):
        def EvalValue(self, x): return [0., 0., float(coil(*x))]
    K = mat(mf.CurlCurlIntegrator(mf.ConstantCoefficient(1/MU))); M = mat(mf.VectorFEMassIntegrator(mf.PWConstCoefficient(mf.Vector([AIR, SIGMA])))); T = Coil(3); I = mf.VectorFEDomainLFCurlIntegrator(T); I.SetIntRule(mf.IntRules.Get(mf.Geometry.CUBE, 8)); b = mf.LinearForm(V); b.AddDomainIntegrator(I); b.Assemble(); d = mf.intArray(); V.GetEssentialTrueDofs(mf.intArray([1]*m.bdr_attributes.Max()), d); free = np.setdiff1d(np.arange(V.GetVSize()), d.ToList())
    [sp.save_npz(k+".npz", sp.triu(q[free][:, free]), compressed=False) for k, q in (("K", K), ("M", M))]; np.savez("b.npz", b=b.GetDataArray()[free], free=free, size=V.GetVSize(), wall=time.time()-t0); print("cells", m.GetNE(), "matrices in %.0f s" % (time.time()-t0))
else:
    S = np.load("solution.npz"); G = {}
    for f in FREQ:
        for k, part in enumerate((S[f"A{f}"].real, S[f"A{f}"].imag)): g = mf.GridFunction(V); g.Assign(0.); g.GetDataArray()[:] = part; G[f, k] = g
    def field(what, p, f):
        _, E, P = m.FindPoints(np.asarray(p)); out = np.zeros(len(p), complex); u = mf.Vector(3)
        for i, (e, q) in enumerate(zip(E, P)):
            for k in (0, 1):
                if what == "B": t = m.GetElementTransformation(int(e)); t.SetIntPoint(q); G[f, k].GetCurl(t, u); out[i] += u[2]*(1, 1j)[k]
                else: G[f, k].GetVectorValue(int(e), q, u); out[i] += -2j*np.pi*f*SIGMA*u[1]*(1, 1j)[k]
        return out
    judge(field, float(np.load("b.npz")["wall"]+S["wall"])+time.time()-t0)
