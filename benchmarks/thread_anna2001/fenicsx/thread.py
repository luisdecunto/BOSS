"""Liquid thread between two plates that are pulled apart (Anna and McKinley 2001), axisymmetric, moving mesh.

Full momentum balance in (r, z), true curvature at the free surface, pinned contact lines, gravity optional.
The mesh is mapped: r = xi*h(z, t), z = H(t)*g(zeta). Flow is implicit; the free surface is advanced after it,
with the capillary force evaluated on the predicted surface (x + dt*u), which keeps large steps stable.
Laws: Newtonian, Oldroyd-B with finite stretch (log-conformation, DEVSS-G + SUPG).

Tests: anna_oil (styrene oil), anna_sm1, anna_sm2, anna_sm3 (the three polymer solutions of the paper).
Settings through the environment: LMAX largest polymer stretch, GMOD modulus (Pa), PRE polymer stretch A_zz before the plates move, GRADE finer mesh at the ends of the thread.
Usage: python thread.py <test> [cells_along] [cells_across] [tag] [time_limit_s]
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from common import BLUE, HEAT, Video, plt, save

test = sys.argv[1]; NZ = int(sys.argv[2]) if len(sys.argv) > 2 else 100; NR = int(sys.argv[3]) if len(sys.argv) > 3 else 5; tag = sys.argv[4] if len(sys.argv) > 4 else test
import os
# The implicit surface-tension term acts like an extra axial viscosity of relative size 2*dt/(3h), so dt/h must be small.
GAM, RHO, CFL = .055, 1400., .04*float(os.environ.get("DT_FACTOR", 1))
R0, H0, VP, GR, dip, t_end, stop = 1e-3, 2e-3, 0., 0., 0., 10., .02
law = dict(etas=5., G=0., lam=1., al=0.); car = None
if test.startswith("anna"):     # Anna and McKinley 2001, fluid SM-1 or styrene oil: plates pulled apart at 1 1/s to 2.72 times the start length, then held
    GAM, RHO, GR, STOP = .0378, 1026., 9.81*float(os.environ.get("GRAV", 1)), 1.; R0, H0, t_end, stop = 1.5e-3, 3e-3, 70., .004; aT = float(os.environ.get("AT", 2.64)); G_ = float(os.environ.get("GMOD", .627)); law = dict(etas=(39.2-3.7*G_)*aT, G=G_, lam=3.7*aT, al=0.); t_end = 1+70*aT   # real temperature 20.9 C: viscosity and relaxation time times aT; divide the time by aT afterwards
    if test in ("anna_sm2", "anna_sm3"):           # the other two polymer solutions of the paper; modulus from Table I and the Zimm spectrum (8 modes)
        e0, l0, aT = dict(anna_sm2=(46.1, 31.1, 2.55), anna_sm3=(55.5, 155., 2.51))[test]; G_ = (e0-34)/(l0*1.824); law = dict(etas=(e0-l0*G_)*aT, G=G_, lam=l0*aT, al=0.); t_end = 1+25*l0*aT
    if test == "anna_oil": R0, H0, t_end, stop, law = 3.5e-3, 7e-3, 60., .01, dict(etas=32.5, G=0., lam=1., al=0.)
H0 *= float(os.environ.get("HEIGHT", .5 if test.startswith("anna") else 1))          # HEIGHT: starting height / diameter; the "aspect ratio 1" of the paper is taken as height / radius
ve = law["G"] > 0; eta0 = car["e0"] if car else law["etas"] + law["G"]*law["lam"]
TR = .02
VIDEO, prof = bool(os.environ.get("VIDEO")), []
LMAX = float(os.environ.get('LMAX', 0))         # largest stretch of the polymer (FENE-P); 0 = no limit
def plate(t):
    if test.startswith('anna'): return (H0*np.exp(t), H0*np.exp(t)*min(1, t/.02)) if t < 1 else (H0*np.e, 0.)
    return H0 + VP*(t - TR*(1-np.exp(-t/TR))), VP*(1-np.exp(-t/TR))

# Scaled units: length R0, stress gamma/R0, velocity gamma/eta0. All fields below are dimensionless.
U0, T0, P0 = GAM/eta0, R0*eta0/GAM, GAM/R0; Re = RHO*U0*R0/eta0; Bo = RHO*GR*R0**2/GAM
es, De, Gp, al = law["etas"]/eta0, law["lam"]/T0, law["G"]/P0, law["al"]
m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, 1]], [NR, NZ], diagonal=mesh.DiagonalType.left_right)
X = m.geometry.x; xi = X[:, 0].copy(); iz = np.rint(X[:, 1]*NZ).astype(int); s_ = np.linspace(0, 1, NZ+1)
grade = s_ + .10*np.sin(4*np.pi*s_)/(4*np.pi)*2 if VP == 0 else s_ - .5*np.sin(2*np.pi*s_)/(2*np.pi)*0       # denser at the plates and at mid-length
if os.environ.get("GRADE"):                        # more layers where a thread joins the two drops
    q_ = np.linspace(0, 1, 4001); c_ = np.r_[0, np.cumsum(1+float(os.environ["GRADE"])*(np.exp(-((q_-.29)/.05)**2)+np.exp(-((q_-.74)/.07)**2)))[:-1]]; grade = np.interp(s_, c_/c_[-1], q_)
def place(h, H): X[:, 0] = xi*h[iz]; X[:, 1] = H*grade[iz]
el = lambda k, **a: basix.ufl.element("Lagrange", "triangle", k, **a)
parts = [el(2, shape=(2,)), el(1)] + ([el(1, shape=(4,)), el(1, shape=(2, 2))] if ve else [])
W = fem.functionspace(m, basix.ufl.mixed_element(parts)); w, wn = fem.Function(W), fem.Function(W)
V, mV = W.sub(0).collapse(); mV = np.asarray(mV[0]); Vr, _ = W.sub(0).sub(0).collapse()
VM = fem.functionspace(m, ("Lagrange", 1, (2,))); wm = fem.Function(VM); dt = fem.Constant(m, 1e-3); g = ufl.grad
u, p = ufl.split(w)[:2]; un = ufl.split(wn)[0]; T = ufl.TestFunctions(W); v, q = T[:2]; r = ufl.SpatialCoordinate(m)[0]
dx, D = ufl.dx(metadata={"quadrature_degree": 5}), lambda a: ufl.sym(g(a)); I = ufl.Identity(2)
fs = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], 1)); ds = ufl.ds(m, subdomain_data=mesh.meshtags(m, 1, np.sort(fs), np.full(len(fs), 1, np.int32)), metadata={"quadrature_degree": 5})
pl = {k: mesh.locate_entities_boundary(m, 1, lambda x, k=k: np.isclose(x[1], k)) for k in (0, 1)}; ax_ = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], 0))
zero, top, zr = fem.Function(V), fem.Function(V), fem.Function(Vr)
bcs = [fem.dirichletbc(zr, fem.locate_dofs_topological((W.sub(0).sub(0), Vr), 1, ax_), W.sub(0).sub(0)), fem.dirichletbc(zero, fem.locate_dofs_topological((W.sub(0), V), 1, pl[0]), W.sub(0)), fem.dirichletbc(top, fem.locate_dofs_topological((W.sub(0), V), 1, pl[1]), W.sub(0))]
if car:
    g2 = 2*ufl.inner(D(u), D(u)) + 2*(u[0]/r)**2; es = car["ei"]/eta0 + (1-car["ei"]/eta0)*(1 + (car["lam"]/T0)**2*g2)**((car["n"]-1)/2)
sig = lambda a, b: 2*es*(ufl.inner(D(a), D(b)) + a[0]*b[0]/r**2)
n = ufl.FacetNormal(m); tg = ufl.as_vector([-n[1], n[0]]); dst = lambda a: ufl.dot(g(a), tg)
capil = (ufl.dot(tg + dt*dst(u), dst(v))*r + v[0])*ds(1)     # surface tension on the predicted surface
F = (Re*(ufl.inner((u-un)/dt, v) + ufl.inner(ufl.dot(g(u), un-wm), v)) + sig(u, v) - p*(ufl.div(v)+v[0]/r) - q*(ufl.div(u)+u[0]/r) + Bo*v[1])*r*dx + capil
if ve:
    s, L = ufl.split(w)[2:]; sn = ufl.split(wn)[2]; t_, HH = T[2:]; P_ = ufl.as_matrix([[s[0], s[1]], [s[1], s[2]]])
    mean, dev = (s[0]+s[2])/2, (s[0]-s[2])/2; rad = ufl.sqrt(dev**2 + s[1]**2 + 1e-12); kk = ufl.max_value(rad, .02); E = ufl.as_matrix([[dev, s[1]], [s[1], -dev]])
    shc = ufl.conditional(ufl.lt(rad, .02), 1+rad**2/6, ufl.sinh(kk)/kk); em = ufl.exp(mean); C = em*(ufl.cosh(rad)*I + shc*E); Ci = (ufl.cosh(rad)*I - shc*E)/em
    J = ufl.as_matrix([[0, 1], [-1, 0]]); Dm = ufl.sym(L); wz = (L[0, 1]-L[1, 0])/2; M = E*J; fac = ufl.conditional(ufl.lt(rad, .02), 1/3., (kk*ufl.cosh(kk)/ufl.sinh(kk)-1)/kk**2)
    ff = 1/(1-(ufl.tr(C)+ufl.exp(s[3]))/LMAX**2) if LMAX else 1.
    rh = 2*Dm + fac*ufl.inner(Dm, M)*M + wz*(J*P_ - P_*J) + (Ci-ff*I)/De - al*(C-2*I+Ci)/De
    cth = ufl.exp(s[3]); rth = 2*u[0]/r + (1/cth-ff)/De - al*(cth-2+1/cth)/De; rhs = ufl.as_vector([rh[0, 0], rh[0, 1], rh[1, 1], rth])
    a_ = un - wm; h_ = fem.Function(fem.functionspace(m, ("DG", 0))); up = t_ + h_/(2*ufl.sqrt(ufl.dot(a_, a_)+1e-6))*ufl.dot(a_, ufl.nabla_grad(t_))
    tau = Gp*(ff*C-I); F += (ufl.inner(tau, D(v)) + Gp*(ff*cth-1)*v[0]/r + 2*(1-es)*ufl.inner(D(u)-ufl.sym(L), D(v)))*r*dx
    F += (ufl.inner((s-sn)/dt + ufl.dot(a_, ufl.nabla_grad(s)) - rhs, up) + ufl.inner(L-g(u), HH))*r*dx
    cell = fem.form(ufl.TestFunction(h_.function_space)*ufl.dx)
PRE = float(os.environ.get("PRE", 1))                # stretch A_zz of the polymer before the plates move
if ve and PRE != 1:
    Vs, ms = W.sub(2).collapse(); f0 = fem.Function(Vs); f0.interpolate(lambda x: np.vstack([0*x[0]-.5*np.log(PRE), 0*x[0], 0*x[0]+np.log(PRE), 0*x[0]-.5*np.log(PRE)])); w.x.array[np.asarray(ms[0])] = f0.x.array; wn.x.array[:] = w.x.array
prob = NonlinearProblem(F, w, bcs=bcs, petsc_options_prefix="fil_", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-7, "snes_atol": 1e-9, "snes_max_it": 15, "snes_linesearch_type": "none"})
e1 = fem.Function(V); e1.x.array.reshape(-1, 2)[fem.locate_dofs_topological(V, 1, pl[1]), 1] = 1
TF = ufl.TestFunction(W); tr = ufl.replace(F, {TF: ufl.as_vector([e1[0], e1[1]] + [0]*(TF.ufl_shape[0]-2))})
force = fem.form(tr); vol = fem.form(r*dx)
h = (1 - dip*np.sin(np.pi*grade)**2)
H, _ = plate(0.); place(h, H/R0); vol0 = fem.assemble_scalar(vol)
vx = V.dofmap.index_map.size_local; m.topology.create_connectivity(0, 2)
surf = np.zeros(NZ+1, int); Xd = V.tabulate_dof_coordinates()                                                  # surface vertices in velocity numbering
for k in range(NZ+1): surf[k] = np.argmin(np.hypot(Xd[:, 0]-h[k], Xd[:, 1]-H/R0*grade[k]))
M1 = VM.tabulate_dof_coordinates(); dxi = np.array([np.argmin(np.hypot(X[:, 0]-a, X[:, 1]-b)) for a, b in M1[:, :2]])       # mesh node of each mesh-velocity dof
# Conservative surface update: h^2 changes by the axial flux through the mid-height planes of the mesh layers.
from scipy.spatial import cKDTree
tree = cKDTree(Xd[:, :2]); xq = np.arange(2*NR+1)/(2*NR); hm_, zm = (h[1:]+h[:-1])/2, H/R0*(grade[1:]+grade[:-1])/2
dist, mid = tree.query(np.stack([np.outer(hm_, xq), np.outer(zm, 0*xq+1)], axis=-1)); assert dist.max() < .1/NR  # diagonal midpoints sit slightly off when h varies
sw = np.ones(2*NR+1); sw[1:-1:2] = 4; sw[2:-1:2] = 2; sw *= 1/(6*NR)*2*xq; dg = np.gradient(grade, edge_order=1); dg[1:-1] = (grade[2:]-grade[:-2])/2; gm = (grade[1:]+grade[:-1])/2
t, hist, snaps, t0, nstep, last = 0., [], [], time.perf_counter(), 0, -1.; step = 1e-3; status = "end of time"
ndof = W.dofmap.index_map.size_global*W.dofmap.index_map_bs; print(tag, "dofs", ndof, f"Re={Re:.2e} Bo={Bo:.2f} De={De:.2f} T0={T0:.3e}s", flush=True)
nextsnap = 0.; w_h = np.zeros(NZ+1); good = None; limit = float(sys.argv[5]) if len(sys.argv) > 5 else 3000.
while t*T0 < t_end:
    hm = h.min(); step = min(step*1.15, .02/T0 if test.startswith('anna') and t*T0 < 1.05 else 1e9, CFL*hm*(8 if ve else 3), min(.02*De, (.05 if t*T0 < 20 else .12) if test.startswith('anna') else 1e9) if ve else 1e9, .02*H/max(VP, 1e-12)/T0); dt.value = step
    Hn, Vn = plate((t+step)*T0); top.x.array.reshape(-1, 2)[:, 1] = Vn/U0
    if ve: h_.x.array[:] = np.sqrt(2*fem.assemble_vector(cell).array)
    try: prob.solve(); ok = prob.solver.getConvergedReason() > 0
    except Exception: ok = False
    if not ok:
        w.x.array[:] = wn.x.array; step *= .4
        if step < 1e-7: status = "Newton failed"; break
        continue
    f = -fem.assemble_scalar(force)*2*np.pi if VP or ve else 0.; uz = w.x.array[mV].reshape(-1, 2)[mid, 1]
    flux = ((h[1:]+h[:-1])/2)**2*((uz - (Vn/U0*gm)[:, None]) @ sw); Q = h**2*H/R0*dg; Q[1:-1] -= step*np.diff(flux)
    hn = np.sqrt(np.maximum(Q/(Hn/R0*dg), 0)); hn[0] = hn[-1] = 1.
    if hn.min() <= 0: status = "surface crossed the axis"; break
    old = X[:, :2].copy(); place(hn, Hn/R0); wm.x.array.reshape(-1, 2)[:] = ((X[:, :2]-old)/step)[dxi]; wn.x.array[:] = w.x.array; h, H, t, nstep = hn, Hn, t+step, nstep+1
    hist.append([t*T0, h.min()*R0, H, f*GAM*R0, fem.assemble_scalar(vol)/vol0-1, grade[h.argmin()]*H, np.interp(.5, grade, h)*R0])
    if nstep == 1 or t*T0 > 1.01*prof[-1][0]+.02 or h.min() < stop: prof.append((t*T0, h*R0, grade*H))
    if VIDEO and (t*T0 >= nextsnap or h.min() < stop): snaps.append((t*T0, X[:, :2].copy(), w.x.array.copy())); nextsnap = t*T0 + .004
    if nstep % 20 == 0: print(f"t={t*T0:.4f}s hmin={h.min():.4f} dt={step:.1e} H={H*1e3:.2f}mm F={hist[-1][3]*1e3:.3f}mN vol={hist[-1][4]:.1e} it={prob.solver.getIterationNumber()} wall={time.perf_counter()-t0:.0f}", flush=True)
    if nstep % 200 == 0: np.save(f"thread_{tag}.npy", np.array(hist)); np.savez(f"thread_{tag}_now.npz", h=h*R0, z=grade*H)
    if h.min() < stop: status = "reached the stop radius"; break
    if time.perf_counter()-t0 > limit: status = "time limit"; break
A = np.array(hist); np.save(f"thread_{tag}.npy", A); res = dict(tag=tag, dofs=ndof, steps=nstep, status=status, t_end=A[-1, 0], hmin_mm=A[-1, 1]*1e3, length_mm=A[-1, 2]*1e3, volume_drift=A[-1, 4], wall=time.perf_counter()-t0)
np.savez_compressed(f"thread_{tag}_profile.npz", h=h*R0, z=grade*H)
print(res); save("thread_"+tag, res)
np.savez_compressed(f"shape_{tag}.npz", t=[q[0] for q in prof], r=np.array([q[1] for q in prof], "f4"), z=np.array([q[2] for q in prof], "f4"))
if not VIDEO: raise SystemExit
from matplotlib.tri import Triangulation
from common import triangulation
Tm = m.geometry.dofmap; vid = Video(f"thread_{tag}.mp4", 20); fig, ax = plt.subplots(1, 2, figsize=(10, 7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.5])); Hm = A[:, 2].max()*1e3
S1 = fem.functionspace(m, ("DG", 0)); szz = fem.Function(S1); expr = 2*es*u[1].dx(1) - 2*es*u[0].dx(0) + (Gp*(C[1, 1]-C[0, 0]) if ve else 0); ex = fem.Expression(expr, S1.element.interpolation_points)
vals = []
for _, x, a in snaps: X[:, :2] = x; w.x.array[:] = a; szz.interpolate(ex); vals.append(szz.x.array.copy()*P0)
top_ = np.percentile(np.concatenate(vals), 99.5)
for (ts, x, _), c in zip(snaps, vals):
    a = ax[0]; a.clear(); xm = x*R0*1e3
    for sg in (1, -1): im = a.tripcolor(Triangulation(sg*xm[:, 0], xm[:, 1], Tm), c, cmap=HEAT, vmin=0, vmax=top_)
    hh = xm[:, 1].max(); a.fill_between([-1.3*R0*1e3, 1.3*R0*1e3], hh, hh+.05*Hm, color="#9c9c9c"); a.fill_between([-1.3*R0*1e3, 1.3*R0*1e3], -.05*Hm, 0, color="#9c9c9c"); a.set_ylim(-.05*Hm, 1.06*Hm); a.set_xlim(-1.6*R0*1e3, 1.6*R0*1e3)
    a.set_title(f"t = {ts:.3f} s", loc="left"); a.set_ylabel("Height [mm]"); a.set_xlabel("[mm]"); a.grid(False)
    if ts == snaps[0][0]: fig.colorbar(im, ax=a, label="Extensional stress [Pa]", extend="max")
    k = A[:, 0] <= ts; a = ax[1]; a.clear(); a.semilogy(A[k, 0], A[k, 1]*1e3, color=BLUE); a.set_xlim(0, A[-1, 0]*1.02); a.set_ylim(stop*R0*1e3*.8, R0*1.3e3); a.set_xlabel("Time [s]"); a.set_title("Smallest radius [mm]", loc="left"); vid.add(fig)
fig.savefig(f"thread_{tag}.png", dpi=130); vid.close()
