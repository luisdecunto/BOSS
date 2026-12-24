"""FEniCSx: the flapping flag as in ../flag_flapping (liquid, flag and moving mesh in one system), and after each step the heat, carried by the flow on the same moving mesh. Without a flag that bends only the flow is solved.
python flag_heat.py MODE CELL_AT_THE_FLAG CELL_AT_THE_WALL TIME_STEP END [MEAN_OVER]"""
import sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from heat import *
mode = sys.argv[1]; hb, hw, dt, END = map(float, sys.argv[2:6]); MEAN = float(sys.argv[6]) if len(sys.argv) > 6 else 3.; bends = mode == "flag"; t0 = time.time()
g_ = make_mesh(mode, hb, hw); md = gio.model_to_mesh(g_.model, MPI.COMM_WORLD, 0, gdim=2); g_.finalize(); m, ct = md.mesh, md.cell_tags; g, dot, inner = ufl.grad, ufl.dot, ufl.inner
fm, emap = mesh.create_submesh(m, 2, ct.find(1))[:2]; V = fem.functionspace(m, ("Lagrange", 2, (2,))); VU = V.clone(); Q = fem.functionspace(fm, ("Lagrange", 1)); W = fem.functionspace(fm, ("Lagrange", 2)); v, u, p = fem.Function(V), fem.Function(VU), fem.Function(Q); v0, u0, T, Tn = fem.Function(V), fem.Function(VU), fem.Function(W), fem.Function(W)
dX = ufl.Measure("dx", m, subdomain_data=ct, metadata={"quadrature_degree": 5}); df, dsol = dX(1), dX(2); I, th = ufl.Identity(2), .5+dt; D0 = fem.functionspace(m, ("DG", 0)); al = fem.Function(D0); vol = fem.assemble_vector(fem.form(ufl.TestFunction(D0)*ufl.dx(m))).array; al.x.array[:] = vol.max()/vol
def kin(a): F = I+g(a); return F, ufl.det(F), ufl.inv(F)
def flow(a, d, w): F, J, Fi = kin(d); G = dot(g(a), Fi); return RF*J*dot(dot(G, a-(u-u0)/dt), w)+J*MU*inner(dot(G+G.T, Fi.T), g(w))
def pk1(d): F = I+g(d); E = .5*(F.T*F-I); return F*(2*MUS*E+LS*ufl.tr(E)*I)
F_, J, Fi = kin(u); J0 = kin(u0)[1]
if bends: fv, fu, fq = ufl.TestFunctions(ufl.MixedFunctionSpace(V, VU, Q))
else: fv, fq = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Q))
F = (RF*(th*J+(1-th)*J0)*inner((v-v0)/dt, fv)+th*flow(v, u, fv)+(1-th)*flow(v0, u0, fv)-p*J*inner(Fi.T, g(fv))-fq*J*ufl.tr(dot(g(v), Fi)))*df
if bends: F += (RS*inner((v-v0)/dt, fv)+inner(th*pk1(u)+(1-th)*pk1(u0), g(fv))+inner(u-u0-dt*(th*v+(1-th)*v0), fu))*dsol+fem.Constant(m, 1e-12)*al*inner(F_-Fi.T+ufl.ln(J)*Fi.T, g(fu))*df
loc = lambda S, w: fem.locate_dofs_geometrical(S, w); cyl = lambda x: np.hypot(x[0]-.2, x[1]-.2) < .0501; inl = lambda x: x[0] < 1e-9; out = lambda x: x[0] > L-1e-9; wal = lambda x: (x[1] < 1e-9) | (x[1] > H-1e-9); vin, z = fem.Function(V), fem.Function(V)
solid_edge = lambda x: cyl(x) | ((x[0] > .24) & (x[0] < .6+1e-9) & (np.abs(x[1]-.2) < .01+1e-9)) if mode == "plate" else cyl(x)          # nothing of the liquid lies inside, so this finds the surface only
bcs = [fem.dirichletbc(vin, loc(V, inl))]+[fem.dirichletbc(z, loc(V, w)) for w in ((wal, solid_edge) if mode != "channel" else (wal,))]
if bends: z2 = fem.Function(VU); bcs += [fem.dirichletbc(z2, loc(VU, w)) for w in (inl, wal, out, cyl)]
prob = petsc.NonlinearProblem(ufl.extract_blocks(F), [v, u, p] if bends else [v, p], bcs=bcs, entity_maps=[emap], petsc_options_prefix="f_", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 60, "snes_linesearch_type": "none", "snes_rtol": 1e-7, "snes_atol": 1e-6, "snes_max_it": 30, "snes_lag_jacobian": 12, "snes_lag_jacobian_persists": True})
# heat: middle of the step for shape, speed and temperature
tt, s = ufl.TrialFunction(W), ufl.TestFunction(W); Fm, Jm, Fim = kin((u+u0)/2); tau = .51
def heat(a): return Jm*dot(dot(g(a), Fim), (v+v0)/2-(u-u0)/dt)*s+AL*Jm*dot(dot(g(a), Fim), dot(g(s), Fim))
A_, L_ = (Jm*tt/dt*s+tau*heat(tt))*df, (Jm*Tn/dt*s-(1-tau)*heat(Tn))*df; fA, fL = fem.form(A_, entity_maps=[emap]), fem.form(L_, entity_maps=[emap]); fR = fem.form((Jm*(T-Tn)/dt*s+heat(tau*T+(1-tau)*Tn))*df, entity_maps=[emap])
Xw = W.tabulate_dof_coordinates()[:, :2]; hot, cold = np.where(wal(Xw.T))[0].astype("i4"), np.setdiff1d(np.where(inl(Xw.T))[0], np.where(wal(Xw.T))[0]).astype("i4"); Tb = [fem.dirichletbc(1., hot, W), fem.dirichletbc(0., cold, W)]; T.x.array[hot] = 1; Tn.x.array[:] = T.x.array
A = petsc.create_matrix(fA); ksp = PETSc.KSP().create(); ksp.setOperators(A); ksp.setType("gmres"); ksp.getPC().setType("ilu"); ksp.setTolerances(rtol=1e-9); ksp.setInitialGuessNonzero(True)
def warm():
    A.zeroEntries(); petsc.assemble_matrix(A, fA, bcs=Tb); A.assemble(); b = petsc.assemble_vector(fL); petsc.apply_lifting(b, [fA], [Tb]); petsc.set_bc(b, Tb); ksp.solve(b, T.x.petsc_vec); assert ksp.getConvergedReason() > 0, ("heat", ksp.getConvergedReason()); b.destroy()
fm.topology.create_connectivity(1, 2); Fx = mesh.exterior_facet_indices(fm.topology); mid = mesh.compute_midpoints(fm, 1, Fx); pick = lambda w: np.sort(Fx[w(mid.T)]); tag = mesh.meshtags(fm, 1, np.r_[pick(wal), pick(inl), pick(out)][o := np.argsort(np.r_[pick(wal), pick(inl), pick(out)])], np.r_[np.full(len(pick(wal)), 1), np.full(len(pick(inl)), 2), np.full(len(pick(out)), 3)][o].astype("i4")); dS = ufl.Measure("ds", fm, subdomain_data=tag); weight = fem.assemble_vector(fem.form(s*dS(1))).array[hot]; fdp = fem.form(p*dS(2)-p*dS(3))
# points of the temperature space among those of the speed
from scipy.spatial import cKDTree
Xv = V.tabulate_dof_coordinates()[:, :2]; near, idx = cKDTree(Xv).query(Xw); assert near.max() < 1e-9; tri = W.dofmap.list; tri = np.concatenate([tri[:, k] for k in ([0, 5, 4], [5, 1, 3], [4, 3, 2], [3, 4, 5])]); H_, tip = Heat(Xw[hot, 0], weight), int(np.argmin(np.hypot(Xv[:, 0]-.6, Xv[:, 1]-.2))); n = sum(f.function_space.dofmap.index_map.size_global*f.function_space.dofmap.index_map_bs for f in ((v, u, p, T) if bends else (v, p, T))); print("cells", m.topology.index_map(2).size_global, "unknowns", n, flush=True)
hist, shots, its, vp, up, pp = [], [], 0, v.x.array.copy(), u.x.array.copy(), p.x.array.copy(); every = max(1, round(.02/dt)); D1 = fem.functionspace(m, ("DG", 1)); Jf, Je = fem.Function(D1), fem.Expression(ufl.det(I+g(u)), D1.element.interpolation_points)
def lag(k): PETSc.Options()["f_snes_lag_jacobian"] = k; prob.solver.setFromOptions()
def attempt():
    global its
    try: prob.solve(); ok = prob.solver.getConvergedReason() > 0
    except Exception: ok = False
    its += prob.solver.getIterationNumber(); Jf.interpolate(Je); return ok and Jf.x.array.min() > 0
for k in range(1, int(round(END/dt))+1):
    t = k*dt; vin.interpolate(lambda x: np.vstack([ramp(t)*6*U*x[1]*(H-x[1])/H**2, 0*x[0]]))
    for a, b in ((v, vp), (u, up)): c = a.x.array.copy(); a.x.array[:] = 2*c-b; b[:] = c
    if not attempt():                                       # once more from the last good state, with a new matrix in every iteration
        v.x.array[:], u.x.array[:], p.x.array[:] = v0.x.array, u0.x.array, pp; lag(1); ok = attempt(); lag(12); assert ok, f"no solution at t = {t}"
    pp[:] = p.x.array; warm(); uu, vv = u.x.array.reshape(-1, 2), v.x.array.reshape(-1, 2); hist.append((t, uu[tip, 0], uu[tip, 1]))
    if k % every == 0 and t > END-MEAN:
        r = fem.assemble_vector(fR).array[hot]/AL; xy = Xw+uu[idx]; H_.add(t, xy, tri, vv[idx, 0], T.x.array, r, fem.assemble_scalar(fdp))
        if t > END-1.1: shots.append(np.r_[t, vv[idx].ravel(), uu[idx].ravel(), T.x.array].astype("f4"))
    v0.x.array[:], u0.x.array[:], Tn.x.array[:] = v.x.array, u.x.array, T.x.array
    if k % 100 == 0: print(f"t {t:.2f} tip {1e3*uu[tip, 1]:.1f} mm, iterations per step {its/k:.1f}, Nu {H_.tot[-1] if H_.tot else 0:.3f}, {time.time()-t0:.0f} s", flush=True)
h = np.array(hist); l = h[h[:, 0] > END-1.6]; per = period_of(l[:, 0], l[:, 2]) if bends else None; r = H_.result(per); r.update(unknowns=n, frequency=1/per if per else None, swing=float((l[:, 2].max()-l[:, 2].min())/2/D), wall=time.time()-t0, tip_t=h[::2, 0].tolist(), tip_y=h[::2, 2].tolist()); json.dump(r, open(f"{mode}.json", "w")); print("RESULT", mode, {a: b for a, b in r.items() if not isinstance(b, list)}, r["nusselt_halves"])
np.savez_compressed(f"fields_{mode}.npz", x=Xw, tri=tri, shots=np.array(shots), flag=Xv[fem.locate_dofs_topological(V, 2, ct.find(2))] if bends else np.zeros((0, 2)))
