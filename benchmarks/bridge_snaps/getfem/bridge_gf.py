"""GetFEM: bridge (large deflection, plane stress) and electric field in the gap, solved together on a mesh that follows the bridge. The program derives forces and stiffness from the two energies. python bridge_gf.py"""
import getfem as gf
from bridge import *
gf.util("trace level", 0); gf.util("warning level", 0); t0 = time.time(); runs = {}
for k, c in CASES.items():
    X, Y = grid(c); m = gf.Mesh("cartesian", X, Y); mfu, mff = gf.MeshFem(m, 2), gf.MeshFem(m, 1); [q.set_classical_fem(2) for q in (mfu, mff)]; mi = gf.MeshIm(m, 5); cv = np.asarray(m.cvid()); mid = np.array([m.pts_from_cvid([int(i)])[0][1].mean() for i in cv]); [m.set_region(i, np.vstack([cv[s], np.full(s.sum(), -1)])) for i, s in ((1, mid > 0), (2, mid < 0))]
    md = gf.Model("real"); md.add_fem_variable("u", mfu); md.add_fem_variable("f", mff); mu, la = c["E"]/2/(1+NU[k]), c["E"]*NU[k]/(1-NU[k]**2); md.add_macro("F", "(Id(2)+Grad_u)"); md.add_macro("E", "((F'*F-Id(2))/2)")
    P = [(1, f"{la/2}*sqr(Trace(E))+{mu}*(E:E)+{c['pre']}*E(1,1)"), (2, "Det(F)*Norm_sqr(Inv(F')*Grad_f)/2"), (2, "Norm_sqr(Grad_u)/2")]; n = mfu.nbdof()+mff.nbdof(); u0, f0 = (int(md.interval_of_variable(q)[0]) for q in "uf"); x, xf = mfu.basic_dof_nodes().T, mff.basic_dof_nodes().T; comp = np.arange(len(x)) % 2; part = np.ones(n, int); part[u0:u0+len(x)] = np.where(x[:, 1] > -1e-9, 0, 2); Z = c["L"]/2; bot, left, right = x[:, 1] < -c["d"]+1e-9, x[:, 0] < 1e-9, x[:, 0] > Z-1e-6; pad = (xf[:, 1] < -c["d"]+1e-9) & (xf[:, 0] > c["pad"][0]*c["L"]-1e-6); wire = xf[:, 1] > -1e-9
    fixed = np.unique(np.r_[u0+np.where(bot | (comp == 0) & (left | right) | (comp == 1) & left & (x[:, 1] > -1e-9))[0], f0+np.where(pad | wire)[0]]); y0 = np.zeros(n); y0[f0:f0+len(xf)] = np.where(pad, 0, np.where(wire, 1, 1+xf[:, 1]/c["d"])); middle = u0+np.argmin(np.hypot(x[:, 0]-Z, x[:, 1])+1e3*(comp == 0))
    def csr(M): M.to_csc(); a, i = M.csc_ind(); return sp.csc_matrix((M.csc_val(), i, a), shape=(n, n)).tocsr()
    def assemble(y): md.to_variables(y); return [np.asarray(gf.asm("generic", mi, 1, q, i, md)).ravel() for i, q in P]+[csr(gf.asm("generic", mi, 2, q, i, md)) for i, q in P]
    runs[k] = pull(c, n, part, fixed, middle, y0, assemble); print(k, "%.0f s" % (time.time()-t0), flush=True)
judge(runs, n, time.time()-t0)
