"""GetFEM: the same foam as in ../fenicsx/rise.py, but followed with the bubbles. Coordinate = gas above a point (0 at the top, growing amount GAS(t) at the bottom), so the height of the foam is a result.
In a slice of bubbles the liquid f = e/(1-e) changes only by the flow w relative to the bubbles: df/dt = dw/d(gas above). Laws and numbers of Yazhgur et al. (2016). python rise_gf.py CELLS HEIGHT"""
import csv, json, os, sys, time
import getfem as gf, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
gf.util("trace level", 0); gf.util("warning level", 0); n, TOP = int(sys.argv[1]), float(sys.argv[2]); RHO, G, MU, S, AL, EM = 998., 9.81, 1.0e-3, 6.25e-4, 7.3, .26
KM, KR = "(pow({e},1.5)/425/sqr(1-2.7*{e}+2.2*sqr({e})))", "(sqr({e})/312/sqr(1-2.15*{e}+1.37*sqr({e})))"          # permeability / radius^2, mobile and rigid bubble surfaces
RUNS = dict(SDS12_10=(10, 523e-6, 37.5e-3, KM), SDS12_30=(30, 558e-6, 37.5e-3, KM), SDS12_DOH3_10=(10, 568e-6, 30.3e-3, KM), SDS12_10_rigid=(10, 523e-6, 37.5e-3, KR)); num = lambda k: eval("lambda e: "+k.format(e="e"), dict(pow=pow, sqr=lambda a: a*a))
suction = lambda e, q: AL*q[2]/q[1]*(EM-e)**2/np.sqrt(e); dP = lambda e, q: AL*q[2]/q[1]*(-2*(EM-e)/e**.5-(EM-e)**2/2/e**1.5)
def steady(q):                                              # the paper's formula for a very long column
    jg, k = q[0]*1e-6/60/S, num(q[3]); f = lambda e: e*jg/(1-e)-q[1]**2*k(e)/MU*RHO*G; m = minimize_scalar(lambda e: -f(e), bounds=(1e-6, .05), method="bounded", options=dict(xatol=1e-10)); jl = f(m.x)
    s = solve_ivp(lambda z, y: [((jl-y[0]*jg/(1-y[0]))*MU/q[1]**2/k(y[0])+RHO*G)/dP(y[0], q)], (0, .3), [EM*(1-1e-6)], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True); return lambda z: s.sol(z)[0]
def rise(q):
    jg = q[0]*1e-6/60/S; z = np.linspace(0, .004, 20001); e_ = np.linspace(.02, EM, 40000)[::-1]; e = np.interp(z, suction(e_, q)/RHO/G, e_); up = np.r_[0, np.cumsum((2-e[1:]-e[:-1])/2*np.diff(z))]; gas = up[-1]          # start: 4 mm of foam at rest
    m = gf.Mesh("cartesian", 1-np.linspace(1, 0, n+1)**2.5); W = gf.MeshFem(m, 1); W.set_classical_fem(2); mi = gf.MeshIm(m, 8); f = m.outer_faces(); m.set_region(1, f[:, m.normal_of_faces(f)[0] > 0]); X = W.basic_dof_nodes()[0]; md = gf.Model("real"); md.add_fem_variable("y", W); md.add_fem_data("y0", W); md.set_variable("y", np.sqrt(EM/np.interp(1-X, up/gas, e))-1); [md.add_initialized_data(a, b) for a, b in (("dt", .2), ("A", gas), ("A0", gas))]
    E, E0 = "(EM/sqr(1+y))".replace("EM", str(EM)), "(EM/sqr(1+y0))".replace("EM", str(EM)); PZ = f"(-(1-{E})*Grad_y/A*{AL*q[2]/q[1]*EM**1.5:.12g}*(2*y+sqr(y))*(4/sqr(1+y)-3*(2*y+sqr(y))/pow(1+y,4)))"; w = f"({q[1]**2/MU:.12g}*{q[3].format(e=E)}*({PZ}-{RHO*G}))"
    md.add_nonlinear_term(mi, f"((A*{E}/(1-{E})-A0*{E0}/(1-{E0}))/dt*Test_y+(X*(A-A0)/dt*{E}/(1-{E})+{w})*Grad_Test_y)/{jg:.12g}"); md.add_Dirichlet_condition_with_simplification("y", 1); high = lambda: float(np.ravel(gf.asm("generic", mi, 0, f"A/(1-{E})", -1, md))[0]); o = np.argsort(-X); t, dt, out, rate = 0., .2, [], jg/.9; H = high()
    while H < TOP-1e-6:
        md.set_variable("y0", md.variable("y")); md.set_variable("A0", gas); gas += jg*dt; t += dt; md.set_variable("A", gas); md.set_variable("dt", dt); a, ok = md.solve("max_res", 1e-9, "max_iter", 60, "lsearch", "simplest", "alpha min", .05)[:2]; assert ok, (t, a); H = high(); y = md.variable("y"); xs = X[o]; e = EM/(1+y[o])**2; zz = np.r_[0, np.cumsum(-np.diff(xs)*gas*(1/(1-e[1:])+1/(1-e[:-1]))/2)]; out.append((t, H, zz*H/zz[-1], e)); dt = min(dt*1.1, .004*TOP/rate, max((TOP-H)/rate, 1e-3))
    return out
D = [r for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/measured.csv") if l[0] != "#")]; res = {}
for name, q in RUNS.items():
    t0 = time.time(); out = rise(q); t, H, z, e = out[-1]; at = lambda a: np.exp(np.interp(a, z, np.log(e))); st = steady(q); M = np.array([(float(r["z_m"]), float(r["liquid"])) for r in D if r["run"] == name.replace("_rigid", "")]); c, zz = at(M[:, 0]), np.linspace(.01, .2, 39); amount = lambda f: np.trapezoid(f, M[:, 0])
    res[name] = dict(time_s=t, height=H, steps=len(out), wall=time.time()-t0, liquid=c.tolist(), z=M[:, 0].tolist(), measured=M[:, 1].tolist(), mean_error=float(np.abs(c-M[:, 1]).mean()/M[:, 1].mean()), amount_error=float(amount(c)/amount(M[:, 1])-1), against_steady=float(np.abs(at(zz)/st(zz)-1).max()), steady=st(zz).tolist(), zz=zz.tolist(), growing=at(zz).tolist()); print("RESULT", name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if not isinstance(v, list)}, flush=True)
json.dump(res, open(f"rise_{n}_{TOP:g}.json", "w"))
