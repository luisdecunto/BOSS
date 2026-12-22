"""GetFEM: blown-up shell and twisted cylinder of rubber, in 3D. python rivlin.py MESH ELEMENT ...      ELEMENT: Q2P1 (displacement and discontinuous pressure), Q2, Q1 (displacement only)"""
import json, sys, time
import getfem as gf, numpy as np
from rubber import *
gf.util("trace level", 0); gf.util("warning level", 0)
def solve(name, el):
    full = gf.Mesh("import", "gmsh", name+".msh"); m = gf.Mesh("clone", full); shell = "shell" in name; body = set(full.region(1)[0]); m.del_convex([c for c in m.cvid() if c not in body]); k = int(el[1]); mixed = el == "Q2P1"
    mf = gf.MeshFem(m, 3); mf.set_fem(gf.Fem(f"FEM_QK(3,{k})")); mi = gf.MeshIm(m, gf.Integ("IM_GAUSS_PARALLELEPIPED(3,%d)" % {2: 5, 1: 3}[k])); X = mf.basic_dof_nodes()[:, 0::3].T; rr = np.linalg.norm(X, axis=1); md = gf.Model("real"); md.add_fem_variable("u", mf); [md.add_initialized_data(a, b) for a, b in (("C1", C1), ("C2", C2), ("K", K))]
    F = "(Id(3)+Grad_u)"; J = f"Det{F}"; I1 = f"pow({J},-2/3)*Norm_sqr{F}"; I2 = f"pow({J},-4/3)*(sqr(Norm_sqr{F})-Norm_sqr({F}'*{F}))/2"; psi = f"C1*({I1}-3)+C2*({I2}-3)"
    if mixed: mp = gf.MeshFem(m, 1); mp.set_fem(gf.Fem("FEM_QK_DISCONTINUOUS(3,1)")); md.add_fem_variable("p", mp); md.add_nonlinear_term(mi, f"{psi}+p*({J}-1)-sqr(p)/(2*K)")
    else: md.add_nonlinear_term(mi, f"{psi}+K/2*sqr({J}-1)")
    # essential conditions as a matrix on the unknowns of u: exact and independent of the element
    n = mf.nbdof(); rows, dofs = [], []
    if shell: hold = np.where(rr < A+1e-6)[0]; free = [3*i+s for s in range(3) for i in np.where((np.abs(X[:, s]) < 1e-7) & (rr >= A+1e-6))[0]]
    else: hold = np.where((X[:, 2] < 1e-7) | (X[:, 2] > 1-1e-7))[0]; free = []
    dofs = np.array([3*i+s for i in hold for s in range(3)]+list(free)); B_ = gf.Spmat("empty", len(dofs), n); [B_.add(i, int(d), 1.) for i, d in enumerate(dofs)]; md.add_variable("mult", len(dofs)); md.add_initialized_data("val", np.zeros(len(dofs))); ib = md.add_constraint_with_multipliers("u", "mult", B_, np.zeros(len(dofs)))
    out, its, t0 = [], 0, time.time(); steps = STEPS_SHELL if shell else STEPS_CYL
    for s in steps:
        x = X[hold]; v = (s-1)*x if shell else np.stack([np.cos(s*x[:, 2])*x[:, 0]-np.sin(s*x[:, 2])*x[:, 1]-x[:, 0], np.sin(s*x[:, 2])*x[:, 0]+np.cos(s*x[:, 2])*x[:, 1]-x[:, 1], 0*x[:, 2]], 1); md.set_private_rhs(ib, np.r_[v.ravel(), np.zeros(len(free))])
        try: a, ok = md.solve("max_res", 1e-9, "max_iter", 30, "lsearch", "simplest", "alpha min", .2)[:2]
        except Exception as e: ok = 0
        if not ok or a >= 30: break
        its += a; lam = md.variable("mult"); fr = np.zeros(n); np.add.at(fr, dofs, -lam); fr = fr.reshape(-1, 3); y = X+md.variable("u").reshape(-1, 3)
        if shell: out.append(float((fr[hold]*y[hold]/np.linalg.norm(y[hold], axis=1)[:, None]).sum()/(np.pi/2*s**2)))
        else: i = X[:, 2] > 1-1e-7; out.append((float((y[i, 0]*fr[i, 1]-y[i, 1]*fr[i, 0]).sum()), float(fr[i, 2].sum())))
    r = dict(element=el, unknowns=int(n+(mp.nbdof() if mixed else 0)), newton=int(its), wall=time.time()-t0, steps=steps[:len(out)].tolist(), completed=len(out) == len(steps))
    if shell: ex = [shell_pressure(s) for s in steps[:len(out)]]; r.update(pressure=out, exact=ex, error=out[-1]/ex[-1]-1 if out else None)
    else: ex = [(torque(s), end_force(s)) for s in steps[:len(out)]]; r.update(torque=[o[0] for o in out], force=[o[1] for o in out], torque_error=out[-1][0]/ex[-1][0]-1 if out else None, force_error=out[-1][1]/ex[-1][1]-1 if out else None)
    print("RESULT", name, {a: b for a, b in r.items() if not isinstance(b, list)}, flush=True); return r
if __name__ == "__main__":
    pre = sys.argv[1]; json.dump({f"{k}_{e}": solve(f"{pre}_{k}", e) for e in sys.argv[2:] for k in ("shell", "cyl")}, open(f"rivlin_{pre}.json", "w"))
