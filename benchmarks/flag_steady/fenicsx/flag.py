"""Turek-Hron fluid-structure interaction, fully monolithic ALE.

One Newton system for velocity, displacement (solid and mesh) and fluid pressure.
FSI1 is steady; FSI2 is a flag with ~8 cm oscillations on a 35 cm beam.
Usage: python flag.py fsi1|fsi2 [beam_cell_size] [dt] [t_end] [tag]
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import os, sys, time
import gmsh, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from common import DIV, INK, SEQ, Video, plt, save, triangulation

case = sys.argv[1]; hb = float(sys.argv[2]) if len(sys.argv) > 2 else .005
P = {"fsi1": dict(U=.2, rs=1e3, mus=.5e6), "fsi2": dict(U=1.0, rs=1e4, mus=.5e6)}[case]
dt = float(sys.argv[3]) if len(sys.argv) > 3 else .005
t_end = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
tag = sys.argv[5] if len(sys.argv) > 5 else case
theta = .5 + dt if case == "fsi2" else 1.0
rf, muf, ls = 1e3, 1.0, 4*P["mus"]             # Poisson 0.4 -> lambda = 4 mu

gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
r = o.addRectangle(0, 0, 0, 2.5, .41); c = o.addDisk(.2, .2, 0, .05, .05)
ch, _ = o.cut([(2, r)], [(2, c)]); b = o.addRectangle(.22, .19, 0, .38, .02)
c2 = o.addDisk(.2, .2, 0, .05, .05); bm, _ = o.cut([(2, b)], [(2, c2)])
_, pm = o.fragment(ch, bm); o.synchronize()
solid = [t for _, t in pm[1]]; fluid = [t for _, t in gmsh.model.getEntities(2) if t not in solid]
gmsh.model.addPhysicalGroup(2, fluid, 1); gmsh.model.addPhysicalGroup(2, solid, 2)
near = [abs(t) for _, t in gmsh.model.getBoundary([(2, s) for s in solid], oriented=False)]
near += [t for d, t in gmsh.model.getEntities(1) if gmsh.model.getType(d, t) != "Line"]
f = gmsh.model.mesh.field; f.add("Distance", 1); f.setNumbers(1, "CurvesList", sorted(set(near))); f.setNumber(1, "Sampling", 200)
f.add("MathEval", 2); f.setString(2, "F", f"{hb} + 0.12*F1"); f.add("MathEval", 3); f.setString(3, "F", "0.04")
f.add("Min", 4); f.setNumbers(4, "FieldsList", [2, 3]); f.setAsBackgroundMesh(4)
for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
gmsh.model.mesh.generate(2)
md = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2); gmsh.finalize(); m, ct = md.mesh, md.cell_tags
fm, emap = mesh.create_submesh(m, 2, ct.find(1))[:2]
V = fem.functionspace(m, ("Lagrange", 2, (2,))); Q = fem.functionspace(fm, ("Lagrange", 1))
VU = V.clone()   # own space, otherwise boundary conditions on v and u are mixed up
v, u, p = fem.Function(V), fem.Function(VU), fem.Function(Q); v0, u0 = fem.Function(V), fem.Function(VU)
fv, fu, fq = ufl.TestFunctions(ufl.MixedFunctionSpace(V, VU, Q))
dX = ufl.Measure("dx", m, subdomain_data=ct, metadata={"quadrature_degree": 5}); df, ds_ = dX(1), dX(2)
I, g = ufl.Identity(2), ufl.grad
D0 = fem.functionspace(m, ("DG", 0)); al = fem.Function(D0)   # stiffer mesh where cells are small
vol = fem.assemble_vector(fem.form(ufl.TestFunction(D0)*ufl.dx(m))).array; al.x.array[:] = (vol.max()/vol)**float(os.environ.get("MESH_STIFFENING", 1))
def kin(a): F = I + g(a); return F, ufl.det(F), ufl.inv(F)
def conv(a, d):
    F, J, Fi = kin(d); return rf*J*ufl.dot(ufl.dot(g(a), Fi), a - (u-u0)/dt)
def visc(a, d):
    F, J, Fi = kin(d); G = ufl.dot(g(a), Fi); return J*muf*ufl.dot(G + G.T, Fi.T)
def pk1(d):
    F = I + g(d); E = .5*(F.T*F - I); return F*(2*P["mus"]*E + ls*ufl.tr(E)*I)
def mesh_stress(d):                                # MESH=neo: rubber-like mesh, its stress grows without limit when a cell is about to fold
    if os.environ.get("MESH") != "neo": return ufl.sym(g(d))
    Fm, Jm, Fim = kin(d); return Fm - Fim.T + ufl.ln(Jm)*Fim.T
F_, J, Fi = kin(u); J0 = kin(u0)[1]; th = theta; ds = ds_
fluid_mom = lambda w: (rf*(th*J + (1-th)*J0)*ufl.inner((v-v0)/dt, w) + ufl.inner(th*conv(v, u) + (1-th)*conv(v0, u0), w)
                       + ufl.inner(th*visc(v, u) + (1-th)*visc(v0, u0), g(w)) - p*J*ufl.inner(Fi.T, g(w)))*df
F = (fluid_mom(fv) - fq*J*ufl.tr(ufl.dot(g(v), Fi))*df
     + (P["rs"]*ufl.inner((v-v0)/dt, fv) + ufl.inner(th*pk1(u) + (1-th)*pk1(u0), g(fv)))*ds
     + ufl.inner(u - u0 - dt*(th*v + (1-th)*v0), fu)*ds                     # solid: du/dt = v
     + fem.Constant(m, 1e-12)*al*ufl.inner(mesh_stress(u), g(fu))*df)          # fluid: move the mesh
Fb = ufl.extract_blocks(F); 
cyl = lambda x: np.hypot(x[0]-.2, x[1]-.2) < .0501
inl = lambda x: np.isclose(x[0], 0); wal = lambda x: np.isclose(x[1], 0) | np.isclose(x[1], .41); out = lambda x: np.isclose(x[0], 2.5)
vin, z = fem.Function(V), fem.Function(V); loc = lambda w: fem.locate_dofs_geometrical(V, w)
def inflow(s): vin.interpolate(lambda x: np.vstack([s*1.5*P["U"]*4*x[1]*(.41-x[1])/.1681, 0*x[0]]))
# Boundary facets only, so that no interior beam node is caught by the cylinder radius test.
m.topology.create_connectivity(1, 2)
bcs = [fem.dirichletbc(vin, loc(inl))] + [fem.dirichletbc(z, loc(w)) for w in (wal, cyl)]
z2 = fem.Function(VU); bcs += [fem.dirichletbc(z2, fem.locate_dofs_geometrical(VU, w)) for w in (inl, wal, out, cyl)]
prob = NonlinearProblem(Fb, [v, u, p], bcs=bcs, entity_maps=[emap], petsc_options_prefix="fsi_", petsc_options={
    "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 60,
    "snes_linesearch_type": "none", "snes_rtol": 1e-7, "snes_atol": 1e-6, "snes_max_it": 30,
    **({"snes_lag_jacobian": 12, "snes_lag_jacobian_persists": True} if case == "fsi2" else {})})
sd = fem.locate_dofs_topological(V, 2, ct.find(2)); cd = loc(cyl); tests = []
for i in (0, 1):
    e = fem.Function(V); A = e.x.array.reshape(-1, 2); A[sd, i] = 1; A[cd, i] = 1; tests.append(e)
forces = [fem.form(-1*fluid_mom(e), entity_maps=[emap]) for e in tests]
X = V.tabulate_dof_coordinates(); tip = np.argmin(np.hypot(X[:, 0]-.6, X[:, 1]-.2))
D1 = fem.functionspace(m, ("DG", 1)); Jmin = fem.Expression(ufl.det(I + g(u)), D1.element.interpolation_points); Jf = fem.Function(D1)   # at the cell corners
dofs = 4*V.dofmap.index_map.size_global + Q.dofmap.index_map.size_global
print("cells", m.topology.index_map(2).size_global, "dofs", dofs, flush=True)
def row(t): return [t, *u.x.array.reshape(-1, 2)[tip], *(fem.assemble_scalar(q) for q in forces)]

if case == "fsi1":
    dt_, t0 = dt, time.perf_counter(); ok = True
    for s in np.r_[np.linspace(.1, 1, 8), np.ones(int(t_end))]:
        inflow(s); prob.solve(); ok &= prob.solver.getConvergedReason() > 0
        v0.x.array[:] = v.x.array; u0.x.array[:] = u.x.array
    r_ = row(0); ref = [2.270e-5, 8.209e-4, 14.295, .7638]
    res = dict(tag=tag, dofs=dofs, converged=bool(ok), seconds=time.perf_counter()-t0,
               **{k: dict(value=a, ref=b_, err=abs(a/b_-1)) for k, a, b_ in zip(("ux", "uy", "drag", "lift"), r_[1:], ref)})
    tr = triangulation(V); np.savez_compressed("fields_flag.npz", x=np.c_[tr.x, tr.y], tri=tr.triangles, u=u.x.array.reshape(-1, 2), v=v.x.array.reshape(-1, 2))
    print(res); save("flag_"+tag, res); raise SystemExit

tri0 = V.dofmap.list; from common import p2_triangles; T = p2_triangles(V)
from matplotlib.tri import Triangulation
fc, sc = ct.find(1), ct.find(2); nc = len(tri0); Tf = T[np.concatenate([fc+k*nc for k in range(4)])]; Ts = T[np.concatenate([sc+k*nc for k in range(4)])]
video = case == "fsi2"
if video:
    vid = Video(f"flag_{tag}.mp4", 25)
    fig, ax = plt.subplots(2, 1, figsize=(12.8, 6.4), constrained_layout=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
retries = 0; hist, its, t0, tr = [], 0, time.perf_counter(), 0; every = max(1, round(.02/dt)); N = int(round(t_end/dt)); status = "completed"
vp, up_, pp = v.x.array.copy(), u.x.array.copy(), p.x.array.copy()
for n in range(1, N+1):
    t = n*dt; inflow(.5*(1-np.cos(np.pi*t/2)) if t < 2 else 1.0)
    for a, b_, old in ((v, vp, 0), (u, up_, 0)):                 # extrapolated first guess
        cur = a.x.array.copy(); a.x.array[:] = 2*cur - b_; b_[:] = cur
    def lag(k):
        PETSc.Options()["fsi_snes_lag_jacobian"] = k; prob.solver.setFromOptions()
    def attempt():
        global its
        try: prob.solve(); bad = prob.solver.getConvergedReason() <= 0
        except Exception: bad = True
        its += prob.solver.getIterationNumber(); Jf.interpolate(Jmin); return bad, Jf.x.array.reshape(-1, 3)[ct.find(1)].min()
    fail, jm = attempt()
    if fail or not jm > 0:                                       # retry from the last good state, fresh Jacobian every iteration
        v.x.array[:], u.x.array[:], p.x.array[:] = v0.x.array, u0.x.array, pp
        lag(1); fail, jm = attempt(); lag(12); retries += 1
    if fail or jm <= 0:
        status = f"stopped at t={t:.3f}: " + ("Newton failed" if fail else "mesh inverted") + f", min J={jm:.3f}"; print(status); break
    pp[:] = p.x.array; hist.append(row(t) + [jm]); v0.x.array[:] = v.x.array; u0.x.array[:] = u.x.array
    if n % 200 == 0: np.savez(f"flag_{tag}_state.npz", v=v.x.array, u=u.x.array, p=p.x.array, vp=vp, up=up_, n=n, hist=np.array(hist))
    if n % 100 == 0: print(f"t={t:.2f} uy={1e3*hist[-1][2]:.2f}mm drag={hist[-1][3]:.1f} minJ={jm:.2f} it/step={its/n:.1f} wall={time.perf_counter()-t0:.0f}s", flush=True)
    if video and n % every == 0 and t > 5:
        k = time.perf_counter(); D = u.x.array.reshape(-1, 2); xy = X[:, :2] + D; sp = np.linalg.norm(v.x.array.reshape(-1, 2), axis=1)
        a = ax[0]; a.clear(); a.tripcolor(Triangulation(xy[:, 0], xy[:, 1], Tf), sp, cmap=SEQ, vmin=0, vmax=2.4, shading="gouraud")
        a.tripcolor(Triangulation(xy[:, 0], xy[:, 1], Ts), np.ones(len(xy)), cmap="Oranges", vmin=0, vmax=1.6)
        a.add_patch(plt.Circle((.2, .2), .05, color="#9c9c9c", zorder=3)); a.set_xlim(0, 1.6); a.set_ylim(0, .41); a.set_aspect("equal"); a.set_axis_off(); a.set_title(f"Flow speed, 0 to 2.4 m/s   t = {t:.2f} s", loc="left")
        h = np.array(hist); a = ax[1]; a.clear(); a.plot(h[:, 0], 1e3*h[:, 2], color="#f47230"); a.set_xlim(0, t_end); a.set_ylim(-95, 95)
        a.set_ylabel("Tip y [mm]"); a.set_xlabel("Time [s]"); vid.add(fig); tr += time.perf_counter() - k
wall = time.perf_counter()-t0-tr
if video and vid.proc: fig.savefig(f"flag_{tag}.png", dpi=130); vid.close()
h = np.array(hist); np.save(f"flag_{tag}.npy", h); L = h[h[:, 0] > h[-1, 0]-1.5]
ma = lambda c: ((L[:, c].max()+L[:, c].min())/2, (L[:, c].max()-L[:, c].min())/2)
y = L[:, 2]-ma(2)[0]; w = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]; zc = L[w, 0] - y[w]*dt/(y[w+1]-y[w])
res = dict(tag=tag, dofs=dofs, dt=dt, status=status, uy_mm=[1e3*q for q in ma(2)], ux_mm=[1e3*q for q in ma(1)], drag=ma(3), lift=ma(4),
           freq=float(1/np.diff(zc).mean()) if len(zc) > 1 else None, min_J=float(h[:, 5].min()), retries=retries, wall=wall, it_per_step=its/max(1, len(h)),
           ref=dict(uy_mm=[1.23, 80.6], ux_mm=[-14.58, 12.44], drag=[208.83, 73.75], lift=[.88, 234.2], freq=2.0))
print(res); save("flag_"+tag, res)
