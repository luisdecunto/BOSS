"""Notched steel plate hit by a projectile (Kalthoff): explicit dynamics with a phase field for the crack. python plate.py PROJECTILE_SPEED CELLS [TIME_US]
Upper half of the plate, 100 x 100 mm, notch 50 mm long at 25 mm height; the edge below it is hit. A projectile of the same steel gives the edge half its own speed.
Material and crack model as in Zhou, Rabczuk and Zhuang (2018): elastic, no plastic flow, no heat."""
import json, sys, time
import basix, basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, create_matrix, create_vector
from mpi4py import MPI
from petsc4py import PETSc
VP, n, tend = float(sys.argv[1]), int(sys.argv[2]), float((sys.argv+[90])[3 if len(sys.argv) > 3 else -1])*1e-6; E, nu, rho, Gc, l0, k0, t_up = 190e9, .3, 8000., 2.213e4, 3.9e-4, 1e-9, 1e-6; B, h = .1, .1/n; v0 = VP/2; t0 = time.time(); la, mu = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu); cd = np.sqrt((la+2*mu)/rho); vR = 2803.
row = n//4; i, j = np.meshgrid(np.arange(n), np.arange(n)); keep = ~((j == row) & (i < n//2)); i, j = i[keep], j[keep]; q = lambda a, b: a+(n+1)*b; C = np.stack([q(i, j), q(i+1, j), q(i, j+1), q(i+1, j+1)], 1).astype(np.int64); X = np.stack([a.ravel()*h for a in np.meshgrid(np.arange(n+1), np.arange(n+1))], 1)          # one row of cells is the notch
m = mesh.create_mesh(MPI.COMM_WORLD, C, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)), X); V, Q = fem.functionspace(m, ("Lagrange", 1, (2,))), fem.functionspace(m, ("Lagrange", 1)); md = dict(quadrature_degree=2, quadrature_scheme="default"); dx = ufl.dx(metadata=md); qe = basix.ufl.quadrature_element("quadrilateral", degree=2); H = fem.Function(fem.functionspace(m, qe))
u, d, w, s, dd = fem.Function(V), fem.Function(Q), ufl.TestFunction(V), ufl.TestFunction(Q), ufl.TrialFunction(Q); e = ufl.sym(ufl.grad(u)); pos = lambda a: (a+abs(a))/2; tr = ufl.tr(e); R = ufl.sqrt(((e[0, 0]-e[1, 1])/2)**2+e[0, 1]**2+1e-22); e1, e2 = tr/2+R, tr/2-R; I = ufl.Identity(2)
P = (e-e2*I)/(2*R); sp = la*pos(tr)*I+2*mu*(pos(e1)*P+pos(e2)*(I-P)); sig = la*tr*I+2*mu*e; psi = la/2*pos(tr)**2+mu*(pos(e1)**2+pos(e2)**2)          # split of the energy into tension and compression (plane strain)
force = fem.form(-ufl.inner(((1-k0)*(1-d)**2+k0-1)*sp+sig, ufl.grad(w))*dx); one = fem.Constant(m, (1., 1.)); M = fem.assemble_vector(fem.form(rho*ufl.inner(one, w)*dx)).array.copy(); pts = basix.make_quadrature(basix.CellType.quadrilateral, 2)[0]; ex = fem.Expression(psi, pts); cells = np.arange(m.topology.index_map(2).size_local, dtype=np.int32)
a = fem.form((Gc*l0*ufl.dot(ufl.grad(dd), ufl.grad(s))+(Gc/l0+2*H)*dd*s)*dx); L = fem.form(2*H*s*dx); A, b = create_matrix(a), None; ks = PETSc.KSP().create(); ks.setType("cg"); ks.getPC().setType("jacobi"); ks.setTolerances(rtol=1e-7); ks.setInitialGuessNonzero(True)
Y = V.tabulate_dof_coordinates()[:, :2]; hit = np.where((Y[:, 0] < 1e-9) & (Y[:, 1] < row*h+1e-9))[0]*2; sym = np.where(Y[:, 1] < 1e-9)[0]*2+1; v = np.zeros(len(M)); dt = .55*h/cd; steps = int(np.ceil(tend/dt)); Z = Q.tabulate_dof_coordinates()[:, :2]; tip0 = np.array([.05, (row+.5)*h]); T, tip, Es, Ed, frames = [], [], [], [], []
en = fem.form((((1-k0)*(1-d)**2+k0-1)*psi+la/2*tr**2+mu*ufl.inner(e, e))*dx); ed = fem.form(Gc*(d**2/2/l0+l0/2*ufl.dot(ufl.grad(d), ufl.grad(d)))*dx); start = None
for k in range(steps+1):
    t = k*dt; F = fem.assemble_vector(force).array; v += dt*F/M; v[hit] = v0*min(1, (t+dt/2)/t_up); v[sym] = 0; u.x.array[:] += dt*v; H.x.array[:] = np.maximum(H.x.array, ex.eval(m, cells).ravel())
    if H.x.array.max() > .02*Gc/l0:                                        # crack field, irreversible through the largest energy so far
        A.zeroEntries(); assemble_matrix(A, a); A.assemble(); b = fem.assemble_vector(L); ks.setOperators(A); ks.solve(b.petsc_vec if hasattr(b, "petsc_vec") else PETSc.Vec().createWithArray(b.array), d.x.petsc_vec); assert ks.getConvergedReason() > 0
    if k % max(1, steps//300) == 0 or k == steps:
        c = d.x.array > .75; c &= np.hypot(*(Z-tip0).T) > 2*l0; T.append(t); far = Z[c][np.argmax(np.hypot(*(Z[c]-tip0).T))] if c.any() else tip0; tip.append(far.tolist()); Es.append(fem.assemble_scalar(en)); Ed.append(fem.assemble_scalar(ed)); start = t if start is None and c.any() else start
    if k % max(1, steps//90) == 0: frames.append((t, d.x.array.astype("f4").copy(), np.hypot(v[0::2], v[1::2]).astype("f4")))
    if k % max(1, steps//10) == 0: print(f"t {t*1e6:.0f} us  crack tip {tip[-1][0]*1e3:.1f} {tip[-1][1]*1e3:.1f} mm  {time.time()-t0:.0f} s", flush=True)
c = (d.x.array > .9) & (np.hypot(*(Z-tip0).T) > 2e-3); main = Z[c]-tip0; g = np.hypot(*main.T) if c.any() else np.zeros(1); L_ = float(g.max())*1e3; angle = None
if L_ > 5: p = main[main[:, 1] > 0]; th = np.arctan2(p[:, 1].sum(), p[:, 0].sum()); far = p[np.argmax(np.hypot(*p.T))]; angle = float(np.degrees(np.arctan2(far[1], far[0]))); first = p[np.hypot(*p.T) < 1.5e-2].sum(0); a0 = float(np.degrees(np.arctan2(first[1], first[0])))
sp_ = np.array([np.hypot(*(np.array(y)-np.array(x))) for x, y in zip(tip[:-20], tip[20:])])/(np.array(T[20:])-np.array(T[:-20])) if len(T) > 25 else np.zeros(1)
res = dict(projectile=VP, cells=n, steps=steps, start_us=start*1e6 if start else None, crack_mm=L_, angle=angle, angle_start=a0 if angle else None, fastest_over_rayleigh=float(sp_.max()/vR), t=T, tip=tip, elastic=Es, crack_energy=Ed, wall=time.time()-t0); json.dump(res, open(f"plate_{VP:g}_{n}.json", "w")); np.savez_compressed(f"fields_plate_{VP:g}_{n}.npz", x=Z.astype("f4"), cells=Q.dofmap.list, t=[f[0] for f in frames], d=[f[1] for f in frames], v=[f[2] for f in frames]); print("RESULT", {k: q for k, q in res.items() if not isinstance(q, list)})
