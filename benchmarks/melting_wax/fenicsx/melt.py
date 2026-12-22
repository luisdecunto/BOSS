"""Wax (octadecane) in a square box melts from the hot left wall. python melt.py MODE N DT [SIGMA TAU T0]      MODE: exact (heat only, exact melt front), flow (with convection)
Lengths / box size, time / (size^2 / viscosity), temperature 0 = melting point, 1 = hot wall. One temperature equation for solid and liquid; the latent heat sits in a
band of width SIGMA around the melting point, and a drag 1/TAU stops the flow in the solid (enthalpy-porosity). T0: temperature of the solid at the start."""
import json, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from mpi4py import MPI
from scipy.optimize import brentq
from scipy.special import erf, erfc
mode, n, dt_ = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); Ra, Pr, Ste, tend = 3.27e5, 56.2, .045, 79.; sig, tau, T0 = (float(a) for a in (sys.argv[4:]+[.004, 1e-12, -.01][len(sys.argv)-4:])); t0 = time.time()
m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, 1]], [n, n if mode == "flow" else 2], mesh.CellType.quadrilateral); c = m.basix_cell(); E = basix.ufl.element
V = fem.functionspace(m, ("Lagrange", 1)); T, Tn, s = fem.Function(V), fem.Function(V), ufl.TestFunction(V); W = fem.functionspace(m, basix.ufl.mixed_element([E("Lagrange", c, 2, shape=(2,)), E("Lagrange", c, 1)])); w, wn = fem.Function(W), fem.Function(W); u, un = ufl.split(w)[0], ufl.split(wn)[0]
dt = fem.Constant(m, dt_); phi = lambda q: .5*(1+ufl.erf(q/sig/2**.5)); g = ufl.grad; dx = ufl.dx(metadata=dict(quadrature_degree=8)); T.x.array[:] = T0; Tn.x.array[:] = T0
bc = [fem.dirichletbc(v, fem.locate_dofs_geometrical(V, lambda x, a=a: np.isclose(x[0], a)), V) for v, a in ((1., 0), (T0, 1))]
F = ((T-Tn)+(phi(T)-phi(Tn))/Ste)/dt*s*dx+ufl.dot(g(T)/Pr, g(s))*dx+(ufl.dot(u, g(T))*s*dx if mode == "flow" else 0)
heat = NonlinearProblem(F, T, bcs=bc, petsc_options_prefix="h_", petsc_options=dict(snes_type="newtonls", snes_linesearch_type="bt", snes_rtol=1e-9, snes_atol=1e-11, snes_max_it=60, ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"))
if mode == "flow":
    (a, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W); d2 = ufl.dx(metadata=dict(quadrature_degree=4)); Vu, _ = W.sub(0).collapse(); Q, _ = W.sub(1).collapse(); z = fem.Function(Vu); wall = mesh.exterior_facet_indices(m.topology) if m.topology.create_connectivity(1, 2) is None else None; one = fem.Function(Q)
    bw = [fem.dirichletbc(z, fem.locate_dofs_topological((W.sub(0), Vu), 1, wall), W.sub(0)), fem.dirichletbc(one, fem.locate_dofs_geometrical((W.sub(1), Q), lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0)), W.sub(1))]
    A = ufl.dot(a-un, v)/dt*d2+ufl.dot(ufl.dot(un, ufl.nabla_grad(a)), v)*d2+ufl.inner(g(a), g(v))*d2-p*ufl.div(v)*d2-q*ufl.div(a)*d2+(1-phi(T))/tau*ufl.dot(a, v)*d2-Ra/Pr*T*v[1]*d2
    flow = LinearProblem(ufl.lhs(A), ufl.rhs(A), u=w, bcs=bw, petsc_options_prefix="f_", petsc_options=dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"))
liq, X = fem.form(phi(T)*dx), V.tabulate_dof_coordinates()[:, :2]; order = np.lexsort((X[:, 0].round(9), X[:, 1].round(9))); nx = n+1; ny = len(X)//nx; xg, yg = X[order, 0].reshape(ny, nx)[0], X[order, 1].reshape(ny, nx)[:, 0]
def front():                                              # melting point (T = 0) on every grid line, from the hot side
    G = T.x.array[order].reshape(ny, nx); out = []
    for r in G: i = int(np.argmax(r < 0)); out.append(float(xg[i-1]+(xg[i]-xg[i-1])*r[i-1]/(r[i-1]-r[i])))
    return out
rows, fr, t, k, its = [], [], 0., 0, 0
while t < tend-1e-9:
    h = min(dt_, .02*1.15**k, tend-t); dt.value = h; old = T.x.array.copy(); heat.solve(); its += heat.solver.getIterationNumber(); assert heat.solver.getConvergedReason() > 0, (t, heat.solver.getConvergedReason(), heat.solver.getKSP().getConvergedReason(), heat.solver.getIterationNumber(), heat.solver.getFunctionNorm())
    if mode == "flow": flow.solve()
    t += h; k += 1; Tn.x.array[:] = T.x.array; wn.x.array[:] = w.x.array; f = front(); rows.append([t, fem.assemble_scalar(liq), max(f), min(f)])
    if len(fr) < t/tend*100 or t >= tend-1e-9 or (abs(t-40) < h/2):
        fr.append((t, T.x.array[order].reshape(ny, nx).astype("f4"), f, np.linalg.norm(w.sub(0).collapse().x.array.reshape(-1, 2), axis=1).astype("f4") if mode == "flow" else 0))
    if k % 40 == 0: print(f"t {t:.1f} melted {rows[-1][1]:.4f} front {min(f):.3f} to {max(f):.3f} {time.time()-t0:.0f} s", flush=True)
res = dict(liquid_at_start=float(.5*(1+erf(T0/sig/2**.5))), mode=mode, n=n, dt=dt_, steps=k, newton=its, melted=rows[-1][1], front_top=fr[-1][2][-1], front_bottom=fr[-1][2][0], rows=rows, y=yg.tolist(), front_end=fr[-1][2], front_40=min(fr, key=lambda q: abs(q[0]-40))[2], dofs=int(V.dofmap.index_map.size_global+W.dofmap.index_map.size_global), wall=time.time()-t0)
if mode == "exact":                                       # Neumann's solution for a half space, solid slightly below its melting point
    L = brentq(lambda l: l*np.sqrt(np.pi)/Ste-np.exp(-l*l)/erf(l)-T0*np.exp(-l*l)/erfc(l), 1e-4, 1); ex = [2*L*np.sqrt(r[0]/Pr) for r in rows]; res.update(front_exact=ex[-1], error=rows[-1][2]/ex[-1]-1, mean_error=float(np.mean([abs(r[2]/e-1) for r, e in zip(rows, ex) if r[0] > 5])))
else: xy = Vu.tabulate_dof_coordinates()[:, :2]; np.savez_compressed(f"fields_melt_{n}_{dt_:g}_{sig:g}_{tau:g}_{-T0:g}.npz", t=[q[0] for q in fr], T=[q[1] for q in fr], f=[q[2] for q in fr], s=[q[3] for q in fr], xy=xy, x=xg, y=yg)
json.dump(res, open(f"melt_{mode}_{n}_{dt_:g}_{sig:g}_{tau:g}_{-T0:g}.json", "w")); print("RESULT", {q: v for q, v in res.items() if not isinstance(v, list)})
