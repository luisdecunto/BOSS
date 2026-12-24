"""Dam break of Martin and Moyce (1952) in FEniCSx. Navier-Stokes + Cahn-Hilliard, density ratio 1000, real water viscosity (base 57.15 mm), streamline-upwind stabilisation.
Units: base a, sqrt(a/g), water density. Usage: python dam.py n2(1|2) [cells_per_base] [eps] [dt]"""
import json, os, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from mpi4py import MPI
n2 = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 20; eps = float(sys.argv[3]) if len(sys.argv) > 3 else .035; dt = float(sys.argv[4]) if len(sys.argv) > 4 else .008; tag = f"fxdam{n2}_{n}"; a_ = .05715; Lx, Ly = 11.5, 1.5 if n2 == 1 else 2.5; e1 = 1e-6/np.sqrt(9.81*a_**3); e2, r2, sig = 1.8e-5/1000/np.sqrt(9.81*a_**3), 1e-3, .072/(1000*9.81*a_**2); mob = .2*eps**2; st = sig*3/(2*np.sqrt(2)); t0 = time.time()
m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [Lx, 1]], [int(Lx*n), int(1.4*n) if n2 == 1 else int(2*n)], diagonal=mesh.DiagonalType.left_right); X = m.geometry.x; X[:, 1] = Ly*X[:, 1]*(.55+.45*X[:, 1])
el = lambda k, **q: basix.ufl.element("Lagrange", "triangle", k, **q); C = fem.functionspace(m, basix.ufl.mixed_element([el(1), el(1)])); W = fem.functionspace(m, basix.ufl.mixed_element([el(2, shape=(2,)), el(1)])); c, c0, w, w0 = fem.Function(C), fem.Function(C), fem.Function(W), fem.Function(W); V, _ = W.sub(0).collapse(); g = ufl.grad; x = ufl.SpatialCoordinate(m); dx = ufl.dx(metadata=dict(quadrature_degree=4)); h = ufl.CellDiameter(m); q2 = lambda y: np.sqrt(2)*eps
c.sub(0).interpolate(lambda y: np.tanh(np.minimum(1-y[0], n2-y[1])/q2(y))); c0.x.array[:] = c.x.array; ph, mu = ufl.split(c); p0, _ = ufl.split(c0); A, B = ufl.TestFunctions(C); u0, _ = ufl.split(w0); un0 = ufl.sqrt(ufl.dot(u0, u0)+1e-8); tau = 1/ufl.sqrt((2/dt)**2+(2*un0/h)**2)
Fc = ((ph-p0)/dt*A-(ph+1)*ufl.dot(u0, g(A))+mob*ufl.dot(g(mu), g(A))+mu*B-st/eps*(ph**3-ph)*B-st*eps*ufl.dot(g(ph), g(B)))*dx+((ph-p0)/dt+ufl.dot(u0, g(ph)))*tau*ufl.dot(u0, g(A))*dx; lu = dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"); ch = NonlinearProblem(Fc, c, petsc_options_prefix="ch_", petsc_options={**lu, "snes_rtol": 1e-6, "snes_atol": 1e-9})
cl = lambda f: ufl.max_value(-1., ufl.min_value(1., f)); rho = lambda f: .5*((1+cl(f))+r2*(1-cl(f))); eta = .5*(e1*(1+cl(ph))+e2*(1-cl(ph))); (u, p), (v, z) = ufl.TrialFunctions(W), ufl.TestFunctions(W); cv = lambda f: ufl.dot(g(f), u0)
aN = (rho(ph)/dt*ufl.inner(u, v)+rho(ph)*ufl.inner(cv(u), v)+2*eta*ufl.inner(ufl.sym(g(u)), ufl.sym(g(v)))-p*ufl.div(v)-z*ufl.div(u)+rho(ph)*tau*ufl.inner(cv(u), cv(v))+.2*ufl.div(u)*ufl.div(v))*dx; LN = (rho(ph)/dt*ufl.inner(u0, v)-(rho(ph)-r2)*v[1]+mu*ufl.dot(g(ph), v))*dx
zv = fem.Function(V); Q, _ = W.sub(1).collapse(); zq = fem.Function(Q); sub = lambda i: W.sub(0).sub(i); S = [sub(i).collapse()[0] for i in (0, 1)]; z1 = [fem.Function(s) for s in S]; bcs = [fem.dirichletbc(zv, fem.locate_dofs_geometrical((W.sub(0), V), lambda y: np.isclose(y[1], 0)), W.sub(0)), fem.dirichletbc(z1[0], fem.locate_dofs_geometrical((sub(0), S[0]), lambda y: np.isclose(y[0], 0) | np.isclose(y[0], Lx)), sub(0)), fem.dirichletbc(zq, fem.locate_dofs_geometrical((W.sub(1), Q), lambda y: np.isclose(y[1], Ly)), W.sub(1))]
ns = LinearProblem(aN, LN, bcs=bcs, u=w, petsc_options_prefix="ns_", petsc_options=lu); Sc, mS = C.sub(0).collapse(); mS = np.asarray(mS[0]); Y = Sc.tabulate_dof_coordinates(); lv = np.unique(np.round(Y[:, 1], 9)); hit = [np.where(np.isclose(Y[:, 1], l))[0] for l in lv[1:max(3, n//5)]]; back = np.where(Y[:, 0] < 1e-9)[0]; back = back[np.argsort(Y[back, 1])]; vol = fem.form(.5*(1+ph)*dx); V0 = fem.assemble_scalar(vol); H, fr, t = [], [], 0.; print(tag, "dofs", sum(s.dofmap.index_map.size_global*s.dofmap.index_map_bs for s in (C, W)), "Re %.0f" % (1/e1), flush=True); hit = [k[np.argsort(Y[k, 0])] for k in hit]
status = "completed"
while t < 7/np.sqrt(n2):
    try: ch.solve(); ns.solve()
    except Exception as e: status = "solver failed"; break
    if not np.isfinite(w.x.array).all() or np.abs(w.x.array).max() > 1e3: status = f"diverged at t={t:.2f}"; break
    t += dt; f = c.x.array[mS]; zf = 0
    for k in hit:
        j = np.where(f[k] > 0)[0]
        if len(j) and j[-1]+1 < len(k): i = j[-1]; zf = max(zf, np.interp(0, [-f[k[i]], -f[k[i+1]]], Y[k[i:i+2], 0]))
    fb = f[back]; j = np.where(fb > 0)[0]; hb = Y[back[j[-1]], 1]/n2 if len(j) else 0; H.append([np.sqrt(n2)*t, zf, hb, fem.assemble_scalar(vol)/V0-1]); c0.x.array[:] = c.x.array; w0.x.array[:] = w.x.array
    if len(H) % 25 == 0: print("T %.2f front %.3f back height %.3f volume %.1e wall %.0f" % (*H[-1], time.time()-t0), flush=True)
    if len(H) % 10 == 0: fr.append((H[-1][0], f.copy()))
    if zf > 10: break
H = np.array(H); data = np.array([l.split(",") for l in open(os.path.join(os.environ["BLOSS_DATA"], "front.csv")) if l[0] in "12"], float); q = data[data[:, 0] == n2]; uz = np.maximum.accumulate(H[:, 1])+1e-9*np.arange(len(H)); sh = {1: .8, 2: 1.19}[n2]-np.interp(1.44, uz, H[:, 0]); ok = (q[:, 1] < H[:, 1].max()) & (q[:, 1] > 1.5); Ts = np.interp(q[:, 1], uz, H[:, 0])+sh; e = (Ts/q[:, 2]-1)[ok]
res = dict(case=tag, status=status, eps=eps, dt=dt, points=int(ok.sum()), mean_time_error=float(e.mean()), rms_time_error=float(np.sqrt((e**2).mean())), volume_change=float(H[-1, 3]), wall=time.time()-t0, T=(H[:, 0]+sh).tolist(), Z=H[:, 1].tolist(), H=H[:, 2].tolist()); json.dump(res, open(f"{tag}.json", "w")); print("RESULT", {k: v for k, v in res.items() if k not in "TZH"}); np.savez_compressed(f"{tag}.npz", x=Y[:, :2], t=[a[0] for a in fr], f=[a[1] for a in fr])
