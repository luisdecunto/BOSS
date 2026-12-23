"""MFEM (PyMFEM): vector potential (one component), polynomials of degree 3. python magnet_mf.py"""
import time
import numpy as np, mfem.ser as mf
from magnet import *
t0 = time.time(); rows = []
for d in sorted({c[0] for c in CASES}):
    M = mf.Mesh(f"wire_{d:g}.msh", 1, 1); fec = mf.H1_FECollection(3, 2); V = mf.FiniteElementSpace(M, fec); ess = mf.intArray(); far = mf.intArray([1, 0]); V.GetEssentialTrueDofs(far, ess); x, y = line_points(d); pts = np.c_[x+1e-9, y]; _, el, ips = M.FindPoints(pts); assert min(el) >= 0
    only = mf.PWConstCoefficient(mf.Vector([0., 1., 0.])); area = mf.LinearForm(V); area.AddDomainIntegrator(mf.DomainLFIntegrator(only)); area.Assemble(); ones = mf.GridFunction(V); ones.Assign(1.); J = .5/area(ones); up = mf.VectorArrayCoefficient(2); up.Set(0, mf.ConstantCoefficient(0.)); wire_y = mf.PWConstCoefficient(mf.Vector([0., 1., 0.])); up.Set(1, wire_y); F = mf.LinearForm(V); F.AddDomainIntegrator(mf.DomainLFGradIntegrator(up)); F.Assemble()          # F(a) = integral of da/dy over the wire
    for mu in [c[1] for c in CASES if c[0] == d]:
        nu = mf.PWConstCoefficient(mf.Vector([1., 1., 1/mu])); A = mf.BilinearForm(V); A.AddDomainIntegrator(mf.DiffusionIntegrator(nu)); A.Assemble(); cur = mf.PWConstCoefficient(mf.Vector([0., J, 0.])); b = mf.LinearForm(V); b.AddDomainIntegrator(mf.DomainLFIntegrator(cur)); b.Assemble(); a = mf.GridFunction(V); a.Assign(0.); S, X, R = mf.OperatorPtr(), mf.Vector(), mf.Vector(); A.FormLinearSystem(ess, a, b, S, X, R); K_ = mf.OperatorHandle2SparseMatrix(S); mf.PCG(K_, mf.GSSmoother(K_), R, X, 0, 5000, 1e-24, 0.); A.RecoverFEMSolution(X, b, a); B = []
        for e, ip in zip(el, ips): T = M.GetElementTransformation(int(e)); T.SetIntPoint(ip); q = mf.Vector(2); a.GetGradient(T, q); B.append((q[1], -q[0]))
        B = np.array(B); rows.append(dict(d=d, mu=mu, wire=-2*J*F(a), iron=stress(x, B[:, 0], B[:, 1]), bx=B[:, 0], by=B[:, 1]))
judge(rows, time.time()-t0, V.GetVSize())
