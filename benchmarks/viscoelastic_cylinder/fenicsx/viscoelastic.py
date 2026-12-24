"""Viscoelastic flow past a cylinder in a channel (Oldroyd-B or Giesekus), steady.

Blockage 1/2, solvent fraction 0.59, creeping flow, Wi = lambda*U/R, half domain by symmetry.
Two formulations: conformation tensor C, and its logarithm Psi (C = exp Psi stays positive).
Both use DEVSS-G and SUPG. Wi is raised until Newton fails: the high-Weissenberg problem.
Usage: python viscoelastic.py conf|log [cylinder_cell_size] [giesekus_alpha] [max_wi] [time_limit_s]
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import sys, time
import basix.ufl, gmsh, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from common import save

form = sys.argv[1]; hc = float(sys.argv[2]) if len(sys.argv) > 2 else .06; AL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.
wmax = float(sys.argv[4]) if len(sys.argv) > 4 else 1.; limit = float(sys.argv[5]) if len(sys.argv) > 5 else 300.
REF = {0.: 132.36, .1: 130.36, .2: 126.62, .3: 123.19, .4: 120.59, .5: 118.83, .6: 117.78, .7: 117.32}   # Oldroyd-B, to be checked by DOI
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
r = o.addRectangle(-8, 0, 0, 20, 2); o.cut([(2, r)], [(2, o.addDisk(0, 0, 0, 1, 1))]); o.synchronize()
gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], 1); arc = [t for d, t in gmsh.model.getEntities(1) if gmsh.model.getType(d, t) != "Line"]
f = gmsh.model.mesh.field; f.add("Distance", 1); f.setNumbers(1, "CurvesList", arc); f.setNumber(1, "Sampling", 200)
f.add("Box", 2)                                  # fine strip in the wake, where the stress concentrates
for k, v in dict(VIn=hc, VOut=.5, XMin=1, XMax=3, YMin=0, YMax=.1, Thickness=2.5).items(): f.setNumber(2, k, v)
f.add("MathEval", 3); f.setString(3, "F", f"{hc} + 0.22*F1"); f.add("MathEval", 4); f.setString(4, "F", "0.4"); f.add("Min", 5); f.setNumbers(5, "FieldsList", [2, 3, 4]); f.setAsBackgroundMesh(5)
for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); m = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh; gmsh.finalize()
el = lambda k, **a: basix.ufl.element("Lagrange", "triangle", k, **a)
W = fem.functionspace(m, basix.ufl.mixed_element([el(2, shape=(2,)), el(1), el(1, shape=(3,)), el(1, shape=(2, 2))]))
w = fem.Function(W); u, p, s, L = ufl.split(w); v, q, t, H = ufl.TestFunctions(W); Wi = fem.Constant(m, 0.); B = .59; I = ufl.Identity(2); g = ufl.grad
dx = ufl.dx(metadata={"quadrature_degree": 6}); D = lambda a: ufl.sym(g(a)); sym = lambda a: ufl.as_matrix([[a[0], a[1]], [a[1], a[2]]]); vec = lambda A: ufl.as_vector([A[0, 0], A[0, 1], A[1, 1]])
P_ = sym(s)
if form == "conf":                                # unknown: (C - I)/Wi, well defined as Wi -> 0
    tau = P_; C = I + Wi*P_
    rhs = L*C + C*L.T - (P_ + AL*Wi*P_*P_)
    adv = Wi*ufl.dot(u, ufl.nabla_grad(s)); R = adv - vec(rhs)
else:                                             # unknown: Psi/Wi; smooth closed forms for a 2x2 symmetric exponential
    mean, dev = (s[0]+s[2])/2, (s[0]-s[2])/2; rad = ufl.sqrt(dev**2 + s[1]**2 + 1e-10); k = Wi*rad
    shc = ufl.conditional(ufl.lt(k, 1e-3), 1 + k**2/6, ufl.sinh(ufl.max_value(k, 1e-3))/ufl.max_value(k, 1e-3))
    E = ufl.as_matrix([[dev, s[1]], [s[1], -dev]]); em = ufl.exp(Wi*mean); C = em*(ufl.cosh(k)*I + Wi*shc*E)
    Wis = ufl.max_value(Wi, 1e-8); tau = (C - I)/Wis; Ci = (ufl.cosh(k)*I - Wi*shc*E)/em
    # Fattal-Kupferman evolution without explicit eigenvectors: 2 D plus a correction for the part of D
    # that is off-diagonal in the eigenframe of C. The factor (k coth k - 1)/rad^2 is smooth at zero stress.
    J = ufl.as_matrix([[0, 1], [-1, 0]]); Dm = ufl.sym(L); wz = (L[0, 1]-L[1, 0])/2; M = E*J; kk = ufl.max_value(k, .02)
    fac = ufl.conditional(ufl.lt(k, .02), Wi**2/3, (kk*ufl.cosh(kk)/ufl.sinh(kk) - 1)/rad**2)
    rot = Wi*wz*(J*P_ - P_*J)                    # rotation by the vorticity
    rhs = 2*Dm + fac*ufl.inner(Dm, M)*M + rot + (Ci - I)/Wis - AL*(C - 2*I + Ci)/Wis
    adv = Wi*ufl.dot(u, ufl.nabla_grad(s)); R = adv - vec(rhs)
D0 = fem.functionspace(m, ("DG", 0)); h = fem.Function(D0); h.x.array[:] = np.sqrt(2*fem.assemble_vector(fem.form(ufl.TestFunction(D0)*ufl.dx(m))).array); un = ufl.sqrt(ufl.dot(u, u) + 1e-4); up = t + h/(2*un)*ufl.dot(u, ufl.nabla_grad(t))
mom = lambda z: ufl.inner(2*B*D(u) + (1-B)*tau + 2*(1-B)*(D(u) - ufl.sym(L)), D(z)) - p*ufl.div(z)
F = (mom(v) - q*ufl.div(u) + ufl.inner(R, up) + ufl.inner(L - g(u), H))*dx
V, _ = W.sub(0).collapse(); Vy, _ = W.sub(0).sub(1).collapse(); T, _ = W.sub(2).collapse(); uin, z0, zy, sin = fem.Function(V), fem.Function(V), fem.Function(Vy), fem.Function(T)
uin.interpolate(lambda x: np.vstack([1.5*(1-x[1]**2/4), 0*x[0]])); cyl = lambda x: np.hypot(x[0], x[1]) < 1.0005
bc = lambda f_, sub, S, wh: fem.dirichletbc(f_, fem.locate_dofs_geometrical((sub, S), wh), sub)
bcs = [bc(zy, W.sub(0).sub(1), Vy, lambda x: np.isclose(x[1], 0) | np.isclose(x[0], 12)), bc(uin, W.sub(0), V, lambda x: np.isclose(x[0], -8)), bc(z0, W.sub(0), V, lambda x: np.isclose(x[1], 2)),
       bc(z0, W.sub(0), V, cyl)]
if AL == 0: bcs.append(bc(sin, W.sub(2), T, lambda x: np.isclose(x[0], -8)))
prob = NonlinearProblem(F, w, bcs=bcs, petsc_options_prefix="ve_", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-9, "snes_atol": 1e-9, "snes_max_it": 15, "snes_linesearch_type": "bt"})
e = fem.Function(V); e.x.array.reshape(-1, 2)[fem.locate_dofs_geometrical(V, cyl), 0] = 1; drag = fem.form(-2*mom(e)*dx)
Q = fem.functionspace(m, ("DG", 1)); dmin = fem.Function(Q); dex = fem.Expression(ufl.det(C), Q.element.interpolation_points)
def inlet(W_):                                    # fully developed Oldroyd-B stress for the inlet profile
    def f_(x):
        gd = -.75*x[1]; Cxx, Cxy = 1+2*(W_*gd)**2, W_*gd
        if form == "conf" or W_ == 0: return np.vstack([2*W_*gd**2, gd, 0*gd]) if form == "conf" else np.vstack([0*gd, 2*gd/2, 0*gd])
        out = np.zeros((3, x.shape[1]))
        for i in range(x.shape[1]):
            la, Z = np.linalg.eigh([[Cxx[i], Cxy[i]], [Cxy[i], 1.]]); G = (Z*np.log(la))@Z.T/W_; out[:, i] = G[0, 0], G[0, 1], G[1, 1]
        return out
    sin.interpolate(f_)
if __name__ == "__main__":
    n = W.dofmap.index_map.size_global*W.dofmap.index_map_bs; name = f"viscoelastic_{form}_h{hc}_a{AL}"; print(name, "dofs", n, flush=True)
    from common import triangulation
    T1 = fem.functionspace(m, ("Lagrange", 2)); tr_ = fem.Function(T1); trx = fem.Expression((1-B)*ufl.tr(tau), T1.element.interpolation_points); tri, keep = triangulation(T1), []
    rows, wi, step, good, last, t0 = [], 0. if form == "conf" else .02, .1, None, None, time.perf_counter()
    while wi <= wmax + 1e-9 and time.perf_counter()-t0 < limit:
        Wi.value = wi; inlet(wi)
        try: prob.solve(); ok = prob.solver.getConvergedReason() > 0
        except Exception: ok = False
        if ok:
            K = fem.assemble_scalar(drag); dmin.interpolate(dex); rf = REF.get(round(wi, 3)) if AL == 0 else None
            rows.append(dict(Wi=round(wi, 4), K=K, ref=rf, err=abs(K/rf-1) if rf else None, min_detC=float(dmin.x.array.min()), max_s=float(np.abs(w.sub(2).collapse().x.array).max()), its=prob.solver.getIterationNumber())); print(rows[-1], flush=True)
            tr_.interpolate(trx); keep.append((wi, tr_.x.array.astype("f4")))                  # polymer stress, for the video
            good, last = w.x.array.copy(), wi; wi = round((np.floor(wi/.1 + 1e-6)+1)*.1, 4) if step == .1 else round(wi+step, 4)
        else:
            if last is None: print("failed at the first step"); break
            step = (wi-last)/2; print(f"  Newton failed at Wi={wi}", flush=True)
            if step < .01: break
            w.x.array[:] = good; wi = round(last+step, 4)
    save(name, dict(dofs=n, last_wi=last, rows=rows, wall=time.perf_counter()-t0)); print("last converged Wi", last, f"{time.perf_counter()-t0:.0f}s")
    if good is not None: np.save(f"{name}.npy", good); np.savez_compressed("fields_visco.npz", x=np.c_[tri.x, tri.y], tri=tri.triangles, wi=[k[0] for k in keep], s=[k[1] for k in keep])
