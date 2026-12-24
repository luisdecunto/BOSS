"""Vortex shedding behind a heated cylinder (DFG 2D-2, Re = 100).

BDF2, semi-implicit convection (extrapolated advecting velocity), one refactorisation per step.
Fully explicit convection was tried first and blew up at dt = 1/800.
Reference (Schaefer & Turek 1996): max drag 3.22-3.24, max lift 0.99-1.01, Strouhal 0.295-0.305.
Usage: python cylinder.py [cylinder_cell_size] [dt] [t_end] [tag]
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import sys, time
import basix.ufl, gmsh, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem.petsc import apply_lifting, assemble_matrix, assemble_vector, create_vector, set_bc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from common import DIV, HEAT, Video, plt, save, triangulation

hc = float(sys.argv[1]) if len(sys.argv) > 1 else 0.006
dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1/250
t_end = float(sys.argv[3]) if len(sys.argv) > 3 else 7.0
tag = sys.argv[4] if len(sys.argv) > 4 else "fine"
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
r = o.addRectangle(0, 0, 0, 2.2, .41); c = o.addDisk(.2, .2, 0, .05, .05)
o.cut([(2, r)], [(2, c)]); o.synchronize()
gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], 1)
arc = [t for d, t in gmsh.model.getEntities(1) if gmsh.model.getType(d, t) != "Line"]
f = gmsh.model.mesh.field; f.add("Distance", 1); f.setNumbers(1, "CurvesList", arc)
f.add("MathEval", 2); f.setString(2, "F", f"{hc} + 0.09*F1"); f.add("MathEval", 3); f.setString(3, "F", "0.028")
f.add("Min", 4); f.setNumbers(4, "FieldsList", [2, 3]); f.setAsBackgroundMesh(4)
for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2)
m = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh; gmsh.finalize()

v2 = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,)); p1 = basix.ufl.element("Lagrange", "triangle", 1)
W = fem.functionspace(m, basix.ufl.mixed_element([v2, p1])); S = fem.functionspace(m, ("Lagrange", 2))
V, vmap = W.sub(0).collapse(); nu, ka = 1e-3, 1e-3/0.71
dx = ufl.dx(metadata={"quadrature_degree": 6})
cyl = lambda x: np.hypot(x[0]-.2, x[1]-.2) < .0502
inlet = lambda x: np.isclose(x[0], 0); walls = lambda x: np.isclose(x[1], 0) | np.isclose(x[1], .41)
uin, zero, Tin, Tcyl = fem.Function(V), fem.Function(V), fem.Function(S), fem.Function(S)
uin.interpolate(lambda x: np.vstack([6*x[1]*(.41-x[1])/.41**2, 0*x[0]])); Tcyl.x.array[:] = 1
loc = lambda w: fem.locate_dofs_geometrical((W.sub(0), V), w)
bu = [fem.dirichletbc(uin, loc(inlet), W.sub(0)), fem.dirichletbc(zero, loc(walls), W.sub(0)),
      fem.dirichletbc(zero, loc(cyl), W.sub(0))]
bT = [fem.dirichletbc(Tin, fem.locate_dofs_geometrical(S, inlet)), fem.dirichletbc(Tcyl, fem.locate_dofs_geometrical(S, cyl))]
(u, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W); T, s = ufl.TrialFunction(S), ufl.TestFunction(S)
un, uo, Tn, To = fem.Function(V), fem.Function(V), fem.Function(S), fem.Function(S); wh = fem.Function(W)
g = ufl.grad; conv = lambda a, b: ufl.dot(g(b), a)
us = 2*un - uo
aU = (1.5/dt*ufl.inner(u, v) + ufl.inner(conv(us, u), v) + nu*ufl.inner(g(u), g(v)) - p*ufl.div(v) - q*ufl.div(u))*dx
LU = ufl.inner((4*un-uo)/(2*dt), v)*dx
aT = (1.5/dt*T*s + ufl.dot(us, g(T))*s + ka*ufl.dot(g(T), g(s)))*dx
LT = (4*Tn-To)/(2*dt)*s*dx


class Linear:
    """Linear system whose matrix is rebuilt in place at every solve."""
    def __init__(self, a, L, bcs, sol):
        self.a, self.L, self.bcs, self.sol = fem.form(a), fem.form(L), bcs, sol
        self.A = A = assemble_matrix(self.a, bcs=bcs); A.assemble(); self.b = create_vector(sol.function_space)
        self.k = PETSc.KSP().create(m.comm); self.k.setOperators(A); self.k.setType("preonly")
        self.k.getPC().setType("lu"); self.k.getPC().setFactorSolverType("mumps")

    def solve(self):
        self.A.zeroEntries(); assemble_matrix(self.A, self.a, bcs=self.bcs); self.A.assemble()
        with self.b.localForm() as l: l.set(0)
        assemble_vector(self.b, self.L); apply_lifting(self.b, [self.a], bcs=[self.bcs])
        set_bc(self.b, self.bcs); self.k.solve(self.b, self.sol.x.petsc_vec); self.sol.x.scatter_forward()


Th = fem.Function(S); flow, heat = Linear(aU, LU, bu, wh), Linear(aT, LT, bT, Th)
# Drag and lift from the momentum residual, more accurate than integrating stress on the surface.
tests = []
for i in (0, 1):
    e = fem.Function(V); e.x.array.reshape(-1, 2)[fem.locate_dofs_geometrical(V, cyl), i] = 1; tests.append(e)
uh, ph, uoo = fem.Function(V), ufl.split(wh)[1], fem.Function(V)
R = lambda e: -20*(ufl.inner((3*uh-4*un+uo)/(2*dt) + conv(uh, uh), e) + nu*ufl.inner(g(uh), g(e)) - ph*ufl.div(e))*dx
forces = [fem.form(R(e)) for e in tests]
un.interpolate(uin); un.x.array.reshape(-1, 2)[fem.locate_dofs_geometrical(V, cyl)] = 0
uo.x.array[:] = un.x.array
vort = fem.Function(S); ve = fem.Expression(un[1].dx(0) - un[0].dx(1), S.element.interpolation_points)
N = int(round(t_end/dt)); every = max(1, int(round(.02/dt))); tri = triangulation(S); vid = None
if tag == "fine":
    vid = Video("cylinder_cylinder.mp4", 25); fig, ax = plt.subplots(2, 1, figsize=(12.8, 6), constrained_layout=True)
dofs = W.dofmap.index_map.size_global*W.dofmap.index_map_bs + S.dofmap.index_map.size_global
print("dofs", dofs, "steps", N, flush=True); hist = []; t0 = time.perf_counter(); tr = 0
for n in range(1, N+1):
    flow.solve(); heat.solve(); uh.x.array[:] = wh.x.array[vmap]
    hist.append([n*dt] + [fem.assemble_scalar(f) for f in forces])
    uo.x.array[:] = un.x.array; un.x.array[:] = uh.x.array; To.x.array[:] = Tn.x.array; Tn.x.array[:] = Th.x.array
    if not np.isfinite(hist[-1][1]) or abs(hist[-1][2]) > 50: raise SystemExit(f"blew up at t={n*dt:.3f}")
    if n % 100 == 0: print(f"t={n*dt:.2f} cd={hist[-1][1]:.3f} cl={hist[-1][2]:.3f} wall={time.perf_counter()-t0:.0f}s", flush=True)
    if vid and n % every == 0 and n*dt > t_end - 4:
        k = time.perf_counter(); vort.interpolate(ve)
        for a, d, cm, lim, ttl in ((ax[0], vort.x.array, DIV, (-25, 25), f"Vorticity [1/s]   t = {n*dt:.2f} s"),
                                   (ax[1], Tn.x.array, HEAT, (0, .5), "Temperature (cylinder = 1, inflow = 0)")):
            a.clear(); a.tripcolor(tri, d, cmap=cm, vmin=lim[0], vmax=lim[1], shading="gouraud")
            a.set_aspect("equal"); a.set_axis_off(); a.set_title(ttl, loc="left")
        vid.add(fig); tr += time.perf_counter() - k
wall = time.perf_counter() - t0 - tr
if vid: fig.savefig("cylinder_cylinder.png", dpi=130); vid.close()
h = np.array(hist); np.save(f"cylinder_{tag}.npy", h); late = h[h[:, 0] > t_end - 1.5]
up = np.where((late[:-1, 2] < 0) & (late[1:, 2] >= 0))[0]
zc = late[up, 0] - late[up, 2]*dt/(late[up+1, 2]-late[up, 2]); period = np.diff(zc)
res = dict(tag=tag, dofs=dofs, dt=dt, steps=N, cd_max=late[:, 1].max(), cl_max=late[:, 2].max(),
           St=.1/period.mean() if len(period) else None, ms_per_step=1e3*wall/N, wall=wall,
           cl_max_prev=h[(h[:, 0] > t_end-3) & (h[:, 0] <= t_end-1.5), 2].max())
print(res); save("cylinder_"+tag, res)
