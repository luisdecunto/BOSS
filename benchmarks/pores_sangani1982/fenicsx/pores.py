"""Porous media at pore scale.

'permeability': Stokes flow through a square array of cylinders; drag per length F/(mu U) against
                Sangani & Acrivos 1982. Mirror symmetry replaces periodic conditions.
'pack': flow through a random grain pack, then a solute front that reacts on the grain surfaces.
"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import sys, time
import basix.ufl, gmsh, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_matrix, assemble_vector, create_vector, set_bc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from common import SEQ, HEAT, Video, plt, save, triangulation
LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}; g = ufl.grad

def domain(Lx, disks, h, hg):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
    r = o.addRectangle(0, 0, 0, Lx, 1); o.cut([(2, r)], [(2, o.addDisk(x, y, 0, a, a)) for x, y, a in disks]); o.synchronize()
    gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], 1)
    arc = [t for d, t in gmsh.model.getEntities(1) if gmsh.model.getType(d, t) != "Line"]
    f = gmsh.model.mesh.field; f.add("Distance", 1); f.setNumbers(1, "CurvesList", arc); f.setNumber(1, "Sampling", 60)
    f.add("MathEval", 2); f.setString(2, "F", f"{hg} + 0.25*F1"); f.add("MathEval", 3); f.setString(3, "F", str(h)); f.add("Min", 4); f.setNumbers(4, "FieldsList", [2, 3]); f.setAsBackgroundMesh(4)
    for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
    gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); m = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh; gmsh.finalize(); return m

def stokes(m, Lx, disks):
    """Unit pressure drop, viscosity 1, symmetry on top and bottom, no slip on grains."""
    el = lambda k, **a: basix.ufl.element("Lagrange", "triangle", k, **a); W = fem.functionspace(m, basix.ufl.mixed_element([el(2, shape=(2,)), el(1)]))
    (u, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W); V, mp = W.sub(0).collapse(); Vy, _ = W.sub(0).sub(1).collapse(); z, zy = fem.Function(V), fem.Function(Vy)
    grain = lambda x: np.any([np.hypot(x[0]-a, x[1]-b) < r*1.002 for a, b, r in disks], axis=0)
    box = lambda x: np.isclose(x[0], 0) | np.isclose(x[0], Lx) | np.isclose(x[1], 0) | np.isclose(x[1], 1)
    bcs = [fem.dirichletbc(zy, fem.locate_dofs_geometrical((W.sub(0).sub(1), Vy), box), W.sub(0).sub(1)), fem.dirichletbc(z, fem.locate_dofs_geometrical((W.sub(0), V), grain), W.sub(0))]
    fi = mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], 0)); ds = ufl.ds(m, subdomain_data=mesh.meshtags(m, 1, np.sort(fi), np.full(len(fi), 1, np.int32)))
    w = LinearProblem((ufl.inner(g(u), g(v)) - p*ufl.div(v) - q*ufl.div(u))*ufl.dx, v[0]*ds(1), bcs=bcs, petsc_options_prefix="st_", petsc_options=LU).solve()
    uh = fem.Function(V); uh.x.array[:] = w.x.array[np.asarray(mp[0])]
    return uh, fem.assemble_scalar(fem.form(uh[0]*ufl.dx))/Lx, W.dofmap.index_map.size_global*W.dofmap.index_map_bs, ds

if sys.argv[1] == "permeability":
    ref = {.1: 24.83, .2: 51.53, .3: 102.90, .4: 217.89, .5: 532.55, .6: 1763., .7: 13520.}; rows, keep = [], {}
    for c, F in ref.items():
        a = np.sqrt(c/np.pi); d = [(.5, .5, a)]; uh, U, n, _ = stokes(domain(1, d, .04, max(.003, min(.02, (1-2*a)/6))), 1, d)
        tr = triangulation(uh.function_space); keep.update({f"x{c}": np.c_[tr.x, tr.y].astype("f4"), f"t{c}": tr.triangles, f"s{c}": (np.linalg.norm(uh.x.array.reshape(-1, 2), axis=1)/U).astype("f4")})
        series = 4*np.pi/(-.5*np.log(c)-.738+c-.887*c**2+2.038*c**3) if c <= .3 else None
        rows.append(dict(solid=c, drag=1/U, ref=F, err=abs(1/U/F-1), series=series, dofs=n)); print(rows[-1], flush=True)
    save("pores_permeability", rows); np.savez_compressed("fields_pores.npz", **keep); raise SystemExit

rng = np.random.default_rng(3); disks = []; Lx = 2.4
for _ in range(40000):
    a = rng.uniform(.045, .085); x, y = rng.uniform(.35+a, 2.05-a), rng.uniform(a+.02, 1-a-.02)
    if all(np.hypot(x-X, y-Y) > a+A+.022 for X, Y, A in disks): disks.append((x, y, a))
t0 = time.perf_counter(); m = domain(Lx, disks, .03, .009); uh, U, nf, _ = stokes(m, Lx, disks); solid = sum(np.pi*a*a for *_, a in disks)/1.7
uh.x.array[:] /= U; ks, D, dt, t_end = .15, .004, .006, 3.0; S = fem.functionspace(m, ("Lagrange", 2)); c, s = ufl.TrialFunction(S), ufl.TestFunction(S); cn, ch = fem.Function(S), fem.Function(S)
def tag(f, i): e = mesh.locate_entities_boundary(m, 1, f); return e, np.full(len(e), i, np.int32)
allb = mesh.exterior_facet_indices(m.topology) if not m.topology.create_connectivity(1, 2) else None
box = np.concatenate([tag(f, 0)[0] for f in (lambda x: np.isclose(x[0], 0), lambda x: np.isclose(x[0], Lx), lambda x: np.isclose(x[1], 0), lambda x: np.isclose(x[1], 1))])
gr = np.setdiff1d(allb, box); ou = tag(lambda x: np.isclose(x[0], Lx), 2)[0]; e = np.r_[gr, ou]; o = np.argsort(e); tg = np.r_[np.full(len(gr), 1), np.full(len(ou), 2)].astype(np.int32)
ds = ufl.ds(m, subdomain_data=mesh.meshtags(m, 1, e[o].astype(np.int32), tg[o])); one = fem.Function(S); one.x.array[:] = 1
b = [fem.dirichletbc(one, fem.locate_dofs_geometrical(S, lambda x: np.isclose(x[0], 0)))]; ch.x.array[b[0].dof_indices()[0]] = 1; cn.x.array[:] = ch.x.array
a = fem.form((c/dt*s + ufl.dot(uh, g(c))*s + D*ufl.dot(g(c), g(s)))*ufl.dx + ks*c*s*ds(1)); L = fem.form(cn/dt*s*ufl.dx)
Am = assemble_matrix(a, bcs=b); Am.assemble(); k = PETSc.KSP().create(m.comm); k.setOperators(Am); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); rhs = create_vector(S)
out, wall_r = fem.form(ch*uh[0]*ds(2)), fem.form(ks*ch*ds(1)); tri = triangulation(S); vid = Video("pores_porous.mp4", 25); hist = []
fig, ax = plt.subplots(2, 1, figsize=(11, 8.6), constrained_layout=True, gridspec_kw=dict(height_ratios=[2.6, 1])); sp = np.linalg.norm(uh.x.array.reshape(-1, 2), axis=1)
for n in range(1, int(round(t_end/dt))+1):
    with rhs.localForm() as l: l.set(0)
    assemble_vector(rhs, L); apply_lifting(rhs, [a], bcs=[b]); set_bc(rhs, b); k.solve(rhs, ch.x.petsc_vec); ch.x.scatter_forward(); cn.x.array[:] = ch.x.array
    hist.append([n*dt, fem.assemble_scalar(out), fem.assemble_scalar(wall_r), ch.x.array.min()])
    if n % 4 == 0:
        q = ax[0]; q.clear(); q.tripcolor(tri, ch.x.array, cmap=SEQ, vmin=0, vmax=1, shading="gouraud"); q.set_facecolor("#dddddd"); q.set_aspect("equal"); q.set_xlim(0, Lx); q.set_ylim(0, 1); q.set_xticks([]); q.set_yticks([]); q.grid(False)
        q.set_title(f"Reactant concentration, 0 to 1 (gray: grains)   t = {n*dt:.2f}", loc="left"); q = ax[1]; q.clear(); h = np.array(hist)
        q.plot(h[:, 0], h[:, 1], color="#257de0"); q.set_xlim(0, t_end); q.set_ylim(0, 1); q.set_xlabel("Time (pore-volume scale: L/U)"); q.set_ylabel("Outlet / inlet"); vid.add(fig)
fig.savefig("pores_porous.png", dpi=130); vid.close(); h = np.array(hist); np.save("pores_pack.npy", h)
res = dict(grains=len(disks), solid_fraction_in_pack=solid, dofs_flow=nf, dofs_solute=S.dofmap.index_map.size_global, permeability=U*1.0, outlet=h[-1, 1], consumed=h[-1, 2], steady_balance=h[-1, 1]+h[-1, 2], c_min=h[:, 3].min(), wall=time.perf_counter()-t0)
print(res); save("pores_pack", res)
