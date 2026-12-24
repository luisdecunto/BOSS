"""The air bubble of Bhaga and Weber (1981) in FEniCSx. Axisymmetric Navier-Stokes + Cahn-Hilliard, real tank radius.
Units: bubble diameter, sqrt(D/g), liquid density. Gas density 1/1000; gas viscosity 1/1000 of the liquid (real: about 1e-5).
Usage: python bubble.py case(a-f) [cells_per_diameter] [eps] [dt] [tag]"""
import csv, json, os, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from mpi4py import MPI
case = sys.argv[1]; nd = int(sys.argv[2]) if len(sys.argv) > 2 else 26; eps = float(sys.argv[3]) if len(sys.argv) > 3 else .03; dt = float(sys.argv[4]) if len(sys.argv) > 4 else .0125; tag = sys.argv[5] if len(sys.argv) > 5 else f"fx_{case}_{nd}"
q = {r["case"]: r for r in csv.DictReader(l for l in open(os.path.join(os.environ["BLOSS_DATA"], "bubble.csv")) if l[0] != "#")}[case]; E, Mo, Re = float(q["E"]), float(q["M"]), float(q["Re"]); sig = 1/E; e1 = (Mo*sig**3)**.25; import os as _o; e2, r2 = e1*float(_o.environ.get('MR', .001)), float(_o.environ.get('RR', 1e-3)); Um = Re*e1; R, Z, zc = 5.6, 8., 1.5; st = sig*3/(2*np.sqrt(2)); TAU = float(_o.environ.get('TAU', .3)); mob = eps**3/(st*TAU)          # TAU: time in which a smeared surface becomes sharp again; must be short compared with the rise (about 10)
t0 = time.time()
ni, no, nz = int(1.4*nd), int(.55*nd), int(Z*nd); m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, Z]], [ni+no, nz], diagonal=mesh.DiagonalType.left_right); X = m.geometry.x; s = np.rint(X[:, 0]*(ni+no)); from scipy.optimize import brentq
k = brentq(lambda k: (k**no-1)/(k-1)/nd-(R-1.4), 1.0001, 2); X[:, 0] = np.where(s <= ni, s/nd, 1.4+(k**np.maximum(s-ni, 0)-1)/(k-1)/nd)
el = lambda k, **a: basix.ufl.element("Lagrange", "triangle", k, **a); C = fem.functionspace(m, basix.ufl.mixed_element([el(2), el(2)])); W = fem.functionspace(m, basix.ufl.mixed_element([el(2, shape=(2,)), el(1)])); c, c0, w, w0 = fem.Function(C), fem.Function(C), fem.Function(W), fem.Function(W); V, _ = W.sub(0).collapse(); g = ufl.grad; x = ufl.SpatialCoordinate(m); r = x[0]; dx = ufl.dx(metadata=dict(quadrature_degree=5))
c.sub(0).interpolate(lambda y: np.tanh((np.hypot(y[0], y[1]-zc)-.5)/(np.sqrt(2)*eps))); c0.x.array[:] = c.x.array; ph, mu = ufl.split(c); p0, _ = ufl.split(c0); a, b = ufl.TestFunctions(C); u0, _ = ufl.split(w0)
GAM = float(_o.environ.get('GAM', 1.))*eps; nrm = g(p0)/ufl.sqrt(ufl.dot(g(p0), g(p0))+1e-4)          # conservative Allen-Cahn: diffusion against a flux that rebuilds the tanh profile; keeps the volume of the bubble
keep = GAM*ufl.dot(g(ph)-(1-ph**2)/(np.sqrt(2)*eps)*nrm, g(a)) if _o.environ.get('MODEL', 'ac') == 'ac' else mob*ufl.dot(g(mu), g(a))
Fc = ((ph-p0)/dt*a-ph*ufl.dot(u0, g(a))+keep+mu*b-st/eps*(ph**3-ph)*b-st*eps*ufl.dot(g(ph), g(b)))*r*dx; lu = dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"); ch = NonlinearProblem(Fc, c, petsc_options_prefix="ch_", petsc_options={**lu, "snes_rtol": 1e-7, "snes_atol": 1e-10})
cl = lambda f: ufl.max_value(-1., ufl.min_value(1., f)); rho = lambda f: .5*((1+cl(f))+r2*(1-cl(f))); eta = .5*(e1*(1+cl(ph))+e2*(1-cl(ph))); (u, p), (v, z) = ufl.TrialFunctions(W), ufl.TestFunctions(W); div = lambda f: f[0].dx(0)+f[1].dx(1)+f[0]/r
import os
OPT = os.environ.get("OPT", "plain,mu").split(","); r1_, r0_ = rho(ph), rho(p0); conv = ufl.inner(ufl.dot(g(u), u0), v)
mass, back = (r1_/dt, r1_/dt) if "plain" in OPT else (.5*(r1_+r0_)/dt, r0_/dt)                      # plain: density at the new time; skew: energy-stable form
cterm = r1_*conv if "plain" in OPT else .5*r1_*(conv-ufl.inner(ufl.dot(g(v), u0), u)); force = -ph*ufl.dot(g(mu), v) if "phi" in OPT else mu*ufl.dot(g(ph), v)
aN = (mass*ufl.inner(u, v)+cterm+2*eta*(ufl.inner(ufl.sym(g(u)), ufl.sym(g(v)))+u[0]*v[0]/r**2)-p*div(v)-z*div(u)+(float(os.environ.get("GD", .2))*div(u)*div(v)))*r*dx; LN = (back*ufl.inner(u0, v)-(r1_-1)*v[1]+force)*r*dx
zv = fem.Function(V); Vx, _ = W.sub(0).sub(0).collapse(); zx = fem.Function(Vx); Q, _ = W.sub(1).collapse(); zq = fem.Function(Q); wall = lambda y: np.isclose(y[0], R) | np.isclose(y[1], 0) | np.isclose(y[1], Z); ax = lambda y: np.isclose(y[0], 0)
bcs = [fem.dirichletbc(zv, fem.locate_dofs_geometrical((W.sub(0), V), wall), W.sub(0)), fem.dirichletbc(zx, fem.locate_dofs_geometrical((W.sub(0).sub(0), Vx), ax), W.sub(0).sub(0)), fem.dirichletbc(zq, fem.locate_dofs_geometrical((W.sub(1), Q), lambda y: np.isclose(y[0], R) & np.isclose(y[1], Z)), W.sub(1))]
ns = LinearProblem(aN, LN, bcs=bcs, u=w, petsc_options_prefix="ns_", petsc_options=lu); un, _ = ufl.split(w); bub = .5*(1-ph); I = [fem.form(f*r*dx) for f in (bub, bub*x[1], bub*un[1])]; V0 = fem.assemble_scalar(I[0]); core = fem.form(ufl.conditional(ufl.lt(ph, 0.), 1., 0.)*r*dx); C0 = fem.assemble_scalar(core); corey = fem.form(ufl.conditional(ufl.lt(ph, 0.), x[1], 0.)*r*dx); body = []          # body: centre of the region that is more gas than liquid, without the thin veil that stays behind
nd_ = sum(s_.dofmap.index_map.size_global*s_.dofmap.index_map_bs for s_ in (C, W)); print(tag, "dofs", nd_, "Um %.4f" % Um, flush=True); H = []; t = 0.; S_, mS = C.sub(0).collapse(); mS = np.ravel(mS); shots = []
while t < 14:
    ch.solve(); ns.solve(); A, y, vz = (fem.assemble_scalar(f) for f in I); t += dt; H.append([t, y/A, vz/A, A/V0-1]); body.append(fem.assemble_scalar(corey)/fem.assemble_scalar(core)); c0.x.array[:] = c.x.array; w0.x.array[:] = w.x.array
    if not np.isfinite(vz) or abs(vz/A) > 5: print('DIVERGED at %.3f' % t, 'max speed at', W.sub(0).collapse()[0].tabulate_dof_coordinates()[np.abs(w.x.array[np.asarray(W.sub(0).collapse()[1][0])]).argmax()//2][:2], flush=True); break
    if len(H) % 10 == 1: shots.append((t, c.x.array[mS].astype("f4")))          # for the video
    if len(H) % 40 == 0: print("t %.2f y %.3f Re %.3f (measured %.2f) left %.3f wall %.0f" % (t, y/A, vz/A/e1, Re, fem.assemble_scalar(core)/C0, time.time()-t0), flush=True)
    if y/A > 5.8 or (t > 6 and np.ptp([h[2] for h in H[-60:]]) < .002*abs(vz/A)): break
np.savez_compressed(f"{tag}.npz", x=S_.tabulate_dof_coordinates()[:, :2], t=[q[0] for q in shots], c=np.array([q[1] for q in shots])); H = np.array(H); body = np.array(body); w_ = body > body[-1]-1.5; U = np.polyfit(H[w_, 0], body[w_], 1)[0]; Uall = H[-40:, 2].mean();          # speed over the last 1.5 diameters
res = dict(case=tag, Re=float(U/e1), Re_measured=Re, error=float(U/Um-1), eps=eps, cells_per_diameter=nd, dt=dt, dofs=nd_, rise=float(H[-1, 1]-zc), volume_change=float(H[-1, 3]), bubble_left=float(fem.assemble_scalar(core)/C0), tau=TAU, wall=time.time()-t0, Re_all_gas=float(Uall/e1), t=H[:, 0].tolist(), y=body.tolist(), v=H[:, 2].tolist()); json.dump(res, open(f"{tag}.json", "w")); print("RESULT", {k: v for k, v in res.items() if k not in "tvy"})
