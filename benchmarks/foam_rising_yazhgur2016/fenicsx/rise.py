"""Foam that forms and climbs a column: gas is blown in at the bottom, liquid is carried up and drains back. python rise.py [CELLS HEIGHT]
e = liquid content. The liquid moves against the bubbles by Darcy's law (permeability R^2 k(e), driven by gravity and by the suction P(e) of the foam);
laws and numbers of Yazhgur et al. (2016), nothing is fitted. The height h follows from the gas blown in; the mesh stretches with it.
Unknown: y with e = EM/(1+y)^2, which keeps e between 0 and EM."""
import json, sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
RHO, G, MU, S, TOP = 998., 9.81, 1.0e-3, 6.25e-4, float((sys.argv+[80, .3])[2 if len(sys.argv) > 2 else -1])                    # water at 20 C; cross-section 2.5 x 2.5 cm; height of the cell
AL, EM = 7.3, .26                                                       # suction law and liquid content at the bottom, equal bubbles in order (eq. 14)
KM, KR = (lambda e: e**1.5/425/(1-2.7*e+2.2*e**2)**2), (lambda e: e**2/312/(1-2.15*e+1.37*e**2)**2)      # mobile and rigid bubble surfaces (eq. 12, 13)
RUNS = dict(SDS12_10=(10, 523e-6, 37.5e-3, KM), SDS12_30=(30, 558e-6, 37.5e-3, KM), SDS12_DOH3_10=(10, 568e-6, 30.3e-3, KM), SDS12_10_rigid=(10, 523e-6, 37.5e-3, KR))       # gas ml/min, bubble radius, surface tension
dP = lambda e, q: AL*q[2]/q[1]*(-2*(EM-e)/e**.5-(EM-e)**2/2/e**1.5)
def steady(q):                                                           # the paper's own way: constant flow of liquid in a very long column
    jg = q[0]*1e-6/60/S; f = lambda e: e*jg/(1-e)-q[1]**2*q[3](e)/MU*RHO*G; m = minimize_scalar(lambda e: -f(e), bounds=(1e-6, .05), method="bounded", options=dict(xatol=1e-10)); jl = f(m.x)
    s = solve_ivp(lambda z, y: [((jl-y[0]*jg/(1-y[0]))*MU/q[1]**2/q[3](y[0])+RHO*G)/dP(y[0], q)], (0, .3), [EM*(1-1e-6)], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True); return lambda z: s.sol(z)[0]
def rise(q, n):
    jg = q[0]*1e-6/60/S; m = mesh.create_interval(MPI.COMM_WORLD, n, [0, 1]); m.geometry.x[:, 0] = m.geometry.x[:, 0]**2.5; W = fem.functionspace(m, ("Lagrange", 2)); y, y0, s = fem.Function(W), fem.Function(W), ufl.TestFunction(W); X = W.tabulate_dof_coordinates()[:, 0]; o = np.argsort(X)
    h, h0, dt, z = fem.Constant(m, .004), fem.Constant(m, .004), fem.Constant(m, .2), ufl.SpatialCoordinate(m)[0]; e, e0 = EM/(1+y)**2, EM/(1+y0)**2; g_ = np.linspace(.02, EM, 40000)[::-1]; y.x.array[:] = np.sqrt(EM/np.interp(X*.004, AL*q[2]/q[1]*(EM-g_)**2/g_**.5/RHO/G, g_))-1; y0.x.array[:] = y.x.array; dx = ufl.dx(metadata=dict(quadrature_degree=8))
    J = (h-h0)/dt; dPdz = AL*q[2]/q[1]*EM**1.5*(2*y+y*y)*(4/(1+y)**2-3*(2*y+y*y)/(1+y)**4)*y.dx(0)/h; w = q[1]**2*q[3](e)/MU*(dPdz-RHO*G); F = (h*e-h0*e0)/dt/jg*s*dx-(e*J*(1-z)+(1-e)*w)/jg*s.dx(0)*dx       # w = flow of liquid relative to the bubbles; none at the top
    bc = fem.dirichletbc(0., fem.locate_dofs_geometrical(W, lambda p: np.isclose(p[0], 0)), W); P = NonlinearProblem(F, y, bcs=[bc], petsc_options_prefix="r_", petsc_options=dict(snes_rtol=1e-9, snes_atol=1e-9, snes_max_it=40, snes_linesearch_type="bt", ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"))
    liq = fem.form(e*dx); gas = float(h.value)*(1-fem.assemble_scalar(liq)); t, out, k = 0., [], 0
    while float(h.value) < TOP-1e-6:
        gas += jg*float(dt.value); t += float(dt.value)
        for i in range(60):                                              # height so that the gas in the foam equals the gas blown in
            H = gas/(1-fem.assemble_scalar(liq)); d = abs(H-float(h.value)); h.value = H; P.solve(); assert P.solver.getConvergedReason() > 0, (t, P.solver.getConvergedReason())
            if d < 1e-9: break
        y0.x.array[:] = y.x.array; h0.value = float(h.value); k += 1; out.append((t, float(h.value), EM/(1+y.x.array[o])**2)); rate = jg/.9; dt.value = min(float(dt.value)*1.1, .004*TOP/rate, max((TOP-float(h.value))/rate, 1e-3))
    return X[o], out
if __name__ == "__main__":
    import csv, os
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80; D = [r for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/measured.csv") if l[0] != "#")]; res, keep = {}, {}
    for name, q in RUNS.items():
        t0 = time.time(); x, out = rise(q, n); t, H, e = out[-1]; at = lambda z: np.exp(np.interp(z, x*H, np.log(e))); st = steady(q); M = np.array([(float(r["z_m"]), float(r["liquid"])) for r in D if r["run"] == name.replace("_rigid", "")]); c, zz = at(M[:, 0]), np.linspace(.01, .2, 39); amount = lambda f: np.trapezoid(f, M[:, 0])
        res[name] = dict(time_s=t, height=H, steps=len(out), wall=time.time()-t0, liquid=c.tolist(), z=M[:, 0].tolist(), measured=M[:, 1].tolist(), mean_error=float(np.abs(c-M[:, 1]).mean()/M[:, 1].mean()), amount_error=float(amount(c)/amount(M[:, 1])-1), against_steady=float(np.abs(at(zz)/st(zz)-1).max()), steady=st(zz).tolist(), zz=zz.tolist(), growing=at(zz).tolist()); print("RESULT", name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if not isinstance(v, list)}, flush=True)
        i = np.unique(np.linspace(0, len(out)-1, 90).astype(int)); keep.update({name+"_t": [out[k][0] for k in i], name+"_h": [out[k][1] for k in i], name+"_e": np.array([out[k][2] for k in i], "f4"), name+"_x": x})
    json.dump(res, open(f"rise_{n}_{TOP:g}.json", "w")); np.savez_compressed(f"fields_rise_{TOP:g}.npz", **keep)
