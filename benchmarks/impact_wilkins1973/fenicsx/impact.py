"""FEniCSx: metal cylinder against a rigid smooth wall (Wilkins and Guinan 1973), second tool next to code_aster (impact.py). Same strengths and elastic constants.
Explicit central differences, axisymmetric bilinear quadrilaterals with F-bar against locking, logarithmic elasticity with von Mises plasticity (radial return in principal axes).
Usage: python impact_fenicsx.py cells_across_radius [length_mm] [material speed ...]; default: every shot of that length"""
import csv, json, os, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from mpi4py import MPI
MATS = dict(steel1090=(2.07e11, .29, 7850., 1.2e9, 0., 1.), tantalum=(1.86e11, .34, 16660., .9e9, 0., 1.), aluminium6061T6=(6.9e10, .33, 2700., 3e8, 1.5e8, .035), copperOFHC=(1.235e11, .35, 8900., 1.2e8, 5e8, .14))


RADIUS, TEND = 3.81e-3, None                                # another case may change these
FRAMES, FR, CELLS = os.environ.get("FRAMES"), [], []
def shot(mt, L0, U, n):
    FR.clear()
    E, nu, rho, Y0, Y1, e1 = MATS[mt]; G, K = E/2/(1+nu), E/3/(1-2*nu); Y = lambda e: Y0+Y1*e/(e1+e); dY = lambda e: Y1*e1/(e1+e)**2; Rb, L = RADIUS, L0*1e-3; nz = int(round(L/Rb*n*.9)); t0 = time.time(); m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [Rb, L]], [n, nz], mesh.CellType.quadrilateral); m.geometry.x[:, 1] = L*(m.geometry.x[:, 1]/L)**1.25
    V = fem.functionspace(m, ("Lagrange", 1, (2,))); u, v = fem.Function(V), ufl.TestFunction(V); md = dict(quadrature_degree=2, quadrature_scheme="default"); dx = ufl.dx(metadata=md); Qe = basix.ufl.quadrature_element("quadrilateral", degree=2); QT = fem.functionspace(m, basix.ufl.quadrature_element("quadrilateral", value_shape=(5,), degree=2)); P = fem.Function(QT); r = ufl.SpatialCoordinate(m)[0]
    pts = basix.make_quadrature(basix.CellType.quadrilateral, 2)[0]; nq = len(pts); nc = m.topology.index_map(2).size_local; cells = np.arange(nc, dtype=np.int32); gu = fem.Expression(ufl.as_vector([u[0].dx(0), u[0].dx(1), u[1].dx(0), u[1].dx(1), u[0]/r]), pts); wq = fem.Expression(ufl.as_vector([r*ufl.JacobianDeterminant(m)]), pts).eval(m, cells).reshape(nc, nq)
    f = fem.form((P[0]*v[0].dx(0)+P[1]*v[0].dx(1)+P[2]*v[1].dx(0)+P[3]*v[1].dx(1)+P[4]*v[0]/r)*r*dx); one = fem.Constant(m, (1., 1.)); M = fem.assemble_vector(fem.form(rho*ufl.inner(one, v)*r*dx)).array.copy(); X = V.tabulate_dof_coordinates(); w = np.zeros(len(M)); w[1::2] = -U; wall = np.where(X[:, 1] < 1e-9)[0]*2+1; axis = np.where(X[:, 0] < 1e-9)[0]*2; w[wall] = 0; w[axis] = 0; tip = np.argmax(X[:, 1]-X[:, 0]*1e-3)*2+1
    Ci = np.zeros((nc*nq, 4)); Ci[:, [0, 2, 3]] = 1; ep = np.zeros(nc*nq); dm = V.dofmap.list; T, Lh, t, k = [], [], 0., 0; tend = TEND or max(3.2*L/U*(1-np.exp(-rho*U*U/2/Y(.3))), 2.5*L/np.sqrt(E/rho)); c = np.sqrt((K+4*G/3)/rho); jo = None; Wp = 0.
    while t < tend:
        g = gu.eval(m, cells).reshape(-1, 5); a, b, cc, d, h = 1+g[:, 0], g[:, 1], g[:, 2], 1+g[:, 3], 1+g[:, 4]; J2 = a*d-b*cc; J = J2*h
        if not np.isfinite(J).all() or J.min() <= 0: return dict(status=f"cell folded at {t*1e6:.1f} us", ratio=None, wall=time.time()-t0)
        Jb = ((J.reshape(nc, nq)*wq).sum(1)/wq.sum(1))[:, None].repeat(nq, 1).ravel(); s = (Jb/J)**(1/3); A, B, C, D, H = a*s, b*s, cc*s, d*s, h*s          # F-bar
        p, q, o, z = Ci.T; b11 = A*(A*p+B*q)+B*(A*q+B*o); b12 = C*(A*p+B*q)+D*(A*q+B*o); b22 = C*(C*p+D*q)+D*(C*q+D*o); b33 = H*H*z       # Ci = [rr, rz, zz, tt]
        mn, df = (b11+b22)/2, (b11-b22)/2; R = np.sqrt(df**2+b12**2); th = .5*np.arctan2(b12, df); cs, sn = np.cos(th), np.sin(th); e = .5*np.log(np.stack([mn+R, np.maximum(mn-R, 1e-12), b33])); tr = e.sum(0); dv = e-tr/3; S = 2*G*dv; se = np.sqrt(1.5*(S*S).sum(0)); fy = se-Y(ep); dg = np.zeros_like(se); pl = fy > 0
        if pl.any():
            x = np.zeros(pl.sum()); e0, s0 = ep[pl], se[pl]
            for _ in range(8): x -= -(s0-3*G*x-Y(e0+x))/(3*G+dY(e0+x))*-1 if False else (3*G*x+Y(e0+x)-s0)/(3*G+dY(e0+x))
            dg[pl] = x
        fac = 1-3*G*dg/np.maximum(se, 1.); dv = dv*fac; ep = ep+dg; tau = K*tr+2*G*dv; ee = np.exp(2*(dv+tr/3)); n11, n22, n12 = ee[0]*cs**2+ee[1]*sn**2, ee[0]*sn**2+ee[1]*cs**2, (ee[0]-ee[1])*cs*sn; iJ = 1/(A*D-B*C); a1, a2, a3, a4 = D*iJ, -B*iJ, -C*iJ, A*iJ
        Ci = np.stack([a1*(a1*n11+a2*n12)+a2*(a1*n12+a2*n22), a3*(a1*n11+a2*n12)+a4*(a1*n12+a2*n22), a3*(a3*n11+a4*n12)+a4*(a3*n12+a4*n22), ee[2]/H**2], 1)
        x = X[:, :2]+u.x.array.reshape(-1, 2); xe = x[dm]; hm = np.sqrt(np.abs((xe[:, 1]-xe[:, 2])[:, 0]*(xe[:, 0]-xe[:, 3])[:, 1]-(xe[:, 1]-xe[:, 2])[:, 1]*(xe[:, 0]-xe[:, 3])[:, 0])/2)/np.maximum(1, 0)
        ed = np.min([np.linalg.norm(xe[:, i]-xe[:, j], axis=1) for i, j in ((0, 1), (1, 3), (3, 2), (2, 0))], axis=0); area = .5*np.abs((xe[:, 3]-xe[:, 0])[:, 0]*(xe[:, 2]-xe[:, 1])[:, 1]-(xe[:, 3]-xe[:, 0])[:, 1]*(xe[:, 2]-xe[:, 1])[:, 0]); lg = np.max([np.linalg.norm(xe[:, i]-xe[:, j], axis=1) for i, j in ((0, 3), (1, 2))], axis=0); hc = np.minimum(ed, area/lg); dt = .4*(hc.min()/c)
        if jo is not None: rate = np.minimum((Jb/jo-1)/dto, 0); tau = tau+rho/J*(1.5*(hc[:, None].repeat(nq, 1).ravel()*rate)**2*-1*-1*0+.06*c*hc[:, None].repeat(nq, 1).ravel()*rate)*1.     # light bulk viscosity
        jo = Jb; dto = dt; t11, t22, t12 = tau[0]*cs**2+tau[1]*sn**2, tau[0]*sn**2+tau[1]*cs**2, (tau[0]-tau[1])*cs*sn; f_ = J/Jb; i2 = 1/J2; P.x.array[:] = np.stack([(t11*d-t12*b)*i2, (-t11*cc+t12*a)*i2, (t12*d-t22*b)*i2, (-t12*cc+t22*a)*i2, tau[2]/h], 1).ravel()*np.repeat(f_, 5)
        F = fem.assemble_vector(f).array; w = w-dt*F/M; w[wall] = 0; w[axis] = 0; u.x.array[:] += dt*w; t += dt; k += 1
        if os.environ.get('DBG') and k % 200 == 1: print(k, 't %.2f us dt %.1e hc %.1e Jmin %.3f ep %.3f vmax %.0f' % (t*1e6, dt, hc.min(), J.min(), ep.max(), abs(w).max()), flush=True)
        if k % 20 == 0: T.append(t); Lh.append(1+u.x.array[tip]/L)
        if FRAMES and t >= len(FR)*tend/80: FR.append((t, x.astype("f4"), ep.reshape(nc, nq).mean(1).astype("f4"))); CELLS[:] = [dm.copy()]          # for the video
    j = int(np.argmin(Lh)); tail = Lh[j:]; ke = .5*(M*w*w).sum(); k0 = .5*M[1::2].sum()*U*U
    return dict(status="completed", ratio=float(np.mean(tail)), ratio_min=float(min(Lh)), foot_mm=float(1e3*u.x.array[np.argmax(X[:, 0]-X[:, 1]*1e3)*2]), kinetic_left=float(ke/k0), max_strain=float(ep.max()), steps=k, t_end=t, wall=time.time()-t0, L=Lh[::10], t=T[::10])


if __name__ == "__main__":
    n = int(sys.argv[1]); L0 = sys.argv[2] if len(sys.argv) > 2 else "23.47"; D = [l for l in csv.reader(x for x in open(os.path.join(os.environ["BLOSS_DATA"], "impact.csv")) if x[0] != "#")][1:]; pick = {(sys.argv[i], sys.argv[i+1]) for i in range(3, len(sys.argv)-1, 2)}
    for mt, l, U, r, _ in D:
        if l != L0 or (pick and (mt, U) not in pick): continue
        q = shot(mt, float(l), float(U), n)
        if FRAMES: np.savez_compressed(f"fields_{mt}_{U}.npz", t=[a[0] for a in FR], x=[a[1] for a in FR], e=[a[2] for a in FR], cells=CELLS[0], measured=float(r))
        old = f"../code_aster/impact_{mt}_{l}_{U}_5.json"; o = json.load(open(old))["ratio"] if os.path.exists(old) else np.nan; json.dump(q, open(f"impactfx_{mt}_{l}_{U}_{n}.json", "w")); print(mt, l, U, "measured", r, "FEniCSx", q["ratio"] and round(q["ratio"], 3), "code_aster %.3f" % o, q["status"], "steps", q.get("steps"), "wall %.0f" % q["wall"], "max strain %.2f" % q.get("max_strain", 0), flush=True)
