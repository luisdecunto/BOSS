"""GetFEM: the oil thread of Anna and McKinley (2001), axisymmetric, very slow flow (no inertia), gravity, moving mesh. python oil_gf.py CELLS_ALONG CELLS_ACROSS STEP [HEIGHT / DIAMETER]
Written on its own, not a copy of thread.py: velocity quadratic, pressure linear on quadrilaterals; surface tension on the surface predicted for the end of the step.
Units: radius of the plates, surface tension / viscosity, their ratio as time (3.01 s, the capillary time of the paper)."""
import json, sys, time
import getfem as gf, numpy as np
gf.util("trace level", 0); gf.util("warning level", 0); nz, nr, cfl = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); height = float(sys.argv[4]) if len(sys.argv) > 4 else .5
R0, GAM, RHO, ETA = 3.5e-3, .0378, 1026., 32.5; T0 = ETA*R0/GAM; Bo = RHO*9.81*R0**2/GAM; H0 = 2*height; s = np.linspace(0, 1, nz+1); g = s-.05*np.sin(4*np.pi*s)/np.pi          # more layers at the plates and in the middle
def plate(t): a = t*T0; return (H0*np.exp(a), H0*np.exp(a)*T0*min(1, a/.02)) if a < 1 else (H0*np.e, 0.)          # position, speed
# The mesh is a fixed square; the shape of the thread enters through the map x (r, z at the nodes). A mesh that really moves fails: GetFEM then makes some nodes double, and the cells come apart.
m = gf.Mesh("cartesian", np.linspace(0, 1, nr+1), s); f = m.outer_faces(); m.set_region(1, f[:, m.normal_of_faces(f)[0] > .5]); mu, mp, mx = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshFem(m, 2); mu.set_classical_fem(2); mp.set_classical_fem(1); mx.set_classical_fem(1); mi = gf.MeshIm(m, 5); D = mu.basic_dof_nodes(); k = np.arange(mu.nbdof()); Dx = mx.basic_dof_nodes(); lay = np.rint(Dx[1]*nz).astype(int)
low, top, ax = D[1] < 1e-9, D[1] > 1-1e-9, (D[0] < 1e-12) & (k % 2 == 0); hold = np.where(low | top | ax)[0]; pull = np.where(top[hold] & (k[hold] % 2 == 1), 1., 0.); B = gf.Spmat("empty", len(hold), len(k)); [B.add(a, int(b), 1.) for a, b in enumerate(hold)]; w = np.where(k % 2 == 1)[0]; w = w[np.lexsort((D[0, w].round(6), D[1, w].round(6)))].reshape(2*nz+1, 2*nr+1)          # vertical speed, rows of nodes from bottom to top
md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); md.add_fem_data("x", mx); [md.add_initialized_data(a, b) for a, b in (("dt", 1.), ("Bo", Bo))]
for a, b in (("GU", "(Grad_u*Inv(Grad_x))"), ("GV", "(Grad_Test_u*Inv(Grad_x))"), ("tn", "(Grad_x*[0;1])")): md.add_macro(a, b)
md.add_linear_term(mi, "Det(Grad_x)*x(1)*(2*Sym(GU):Sym(GV)+2*u(1)*Test_u(1)/sqr(x(1))-p*(Trace(GV)+Test_u(1)/x(1))-Test_p*(Trace(GU)+u(1)/x(1))+Bo*Test_u(2))")
md.add_linear_term(mi, "x(1)*((tn.(Grad_Test_u*[0;1])+dt*(Grad_u*[0;1]).(Grad_Test_u*[0;1]))/Norm(tn))+Norm(tn)*(Test_u(1)+dt*u(1)*Test_u(1)/x(1))", 1)          # surface tension, with the surface moved by dt u
md.add_variable("l", len(hold)); cons = md.add_constraint_with_multipliers("u", "l", B, 0*pull)
def solve(h, H, V, dt):
    q = np.zeros(mx.nbdof()); q[0::2] = Dx[0, 0::2]*h[lay[0::2]]; q[1::2] = H*g[lay[1::2]]; md.set_variable("x", q); md.set_variable("dt", dt); md.set_private_rhs(cons, V*pull); md.solve("max_res", 1e-7, "max_iter", 3, "lsolver", "mumps"); return md.variable("u").copy()
sw = np.zeros(2*nr+1); [np.add.at(sw, [2*a, 2*a+1, 2*a+2], np.array([1, 4, 1])/6/nr) for a in range(nr)]
xi = np.linspace(0, 1, 2*nr+1); dg = np.r_[g[1]-g[0], g[2:]-g[:-2], g[-1]-g[-2]]/2; h, t, t0, out, step = np.ones(nz+1), 0., time.time(), [], 1e-4; gm = (g[1:]+g[:-1])/2; v0 = None
while h.min() > .01 and time.time()-t0 < 3000 and len(out) < 6000:
    a = t*T0; H, V = plate(t); step = min(cfl*h.min()*3, 1.2*step, .04); step = min(step, .012/T0) if a < 1 else step
    if a < 1 < (t+step)*T0+1e-9: step = 1/T0-t+1e-12
    # F: flow through the middle of every layer
    Hn, Vn = plate(t+step); u = solve(h, H, V if a >= 1 else (Hn-H)/step, step); vol = h**2*H*dg; hm = (h[1:]+h[:-1])/2; Vm = (Hn-H)/step; F = np.array([(sw*2*xi*(u[w[2*j+1]]-Vm*gm[j])).sum()*hm[j]**2 for j in range(nz)]); vol[:-1] -= step*F; vol[1:] += step*F
    h = np.sqrt(np.maximum(vol/Hn/dg, 1e-12)); h[0] = h[-1] = 1.; t += step; v0 = v0 or (h**2*Hn*dg).sum(); out.append((t, h.min(), float(np.interp(.5, g, h)), (h**2*Hn*dg).sum()/v0-1))
    if len(out) % 100 == 0: print("t %.3f thinnest %.4f middle %.4f volume %.1e wall %.0f" % (t-1/T0, h.min(), out[-1][2], out[-1][3], time.time()-t0), flush=True)
A = np.array(out); tt, mid = A[:, 0]-1/T0, A[:, 2]*2*R0*1e3; D1 = float(np.interp(0, tt, mid)); k = (tt > 1) & (tt < 4); al = float(-np.polyfit(tt[k]*T0, mid[k]*1e-3, 1)[0]*ETA/2/GAM); r = dict(D1=D1, t_end=float(tt[-1]), alpha=al, steps=len(A), volume_error=float(A[-1, 3]), t=tt.tolist(), mid=mid.tolist(), wall=time.time()-t0); json.dump(r, open("compare_oil.json", "w")); print("RESULT", {a: b for a, b in r.items() if not isinstance(b, list)})
