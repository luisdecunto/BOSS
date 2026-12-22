"""GetFEM: soft half cylinder pressed into a soft slab, then dragged with Coulomb friction. Large strain, large sliding.
Law: W = G/2 (J^(-2/3) I1 - 3) + K/2 (J-1)^2, plane strain. Usage: python getfem_contact.py mesh nu friction press drag tag"""
import json, os, sys, time
import getfem as gf, numpy as np
gf.util_trace_level(0) if hasattr(gf, "util_trace_level") else None
msh, nu, fr, press, drag, tag = sys.argv[1], *map(float, sys.argv[2:6]), sys.argv[6]; E = 1.; G, K = E/(2*(1+nu)), E/(3*(1-2*nu)); t0 = time.time()
full = gf.Mesh("import", "gmsh_with_lower_dim_elt" if False else "gmsh", msh+".msh"); reg = {r: full.region(r) for r in full.regions()}
def part(r):
    m = gf.Mesh("clone", full); keep = set(m.region(r)[0]); m.del_convex([c for c in m.cvid() if c not in keep]); return m
m1, m2 = part(1), part(2)
def bnd(m, name, test):
    f = m.outer_faces(); ok = []
    for c, k in f.T:
        p = m.pts(m.pid_in_faces(np.array([[c], [k]]))) if False else m.pts(m.pid_from_cvid(int(c))[0]); n = m.normal_of_face(int(c), int(k)) if hasattr(m, "normal_of_face") else None; ok.append((c, k))
    return np.array(ok).T
F1, F2 = m1.outer_faces(), m2.outer_faces(); N = lambda m, F: np.array([m.normal_of_face(int(c), int(k)) for c, k in F.T]); n1, n2 = N(m1, F1), N(m2, F2)
m1.set_region(11, F1[:, n1[:, 1] > .999]); m1.set_region(12, F1[:, n1[:, 1] < .999]); m2.set_region(21, F2[:, n2[:, 1] < -.999]); m2.set_region(22, F2[:, n2[:, 1] > .999])
mf1, mf2 = gf.MeshFem(m1, 2), gf.MeshFem(m2, 2); mf1.set_classical_fem(2); mf2.set_classical_fem(2); ml = gf.MeshFem(m1, 2); ml.set_classical_fem(1); mi1, mi2 = gf.MeshIm(m1, 4), gf.MeshIm(m2, 4)
md = gf.Model("real"); md.add_fem_variable("u1", mf1); md.add_fem_variable("u2", mf2); md.add_filtered_fem_variable("lam", ml, 12); [md.add_fem_data(w, m) for w, m in (("w1", mf1), ("w2", mf2))]
md.add_initialized_data("G", G); md.add_initialized_data("K", K); W = "G/2*(pow(Det(Id(2)+Grad_{u}),-2/3)*(Norm_sqr(Id(2)+Grad_{u})+1)-3)+K/2*sqr(Det(Id(2)+Grad_{u})-1)"; w1, w2 = W.replace("{u}", "u1"), W.replace("{u}", "u2")
md.add_nonlinear_term(mi1, w1); md.add_nonlinear_term(mi2, w2); md.add_initialized_data("top", [0., 0.]); md.add_Dirichlet_condition_with_multipliers(mi1, "u1", mf1, 11, "top"); md.add_Dirichlet_condition_with_multipliers(mi2, "u2", mf2, 21)
md.add_initialized_data("r", 10*E); md.add_initialized_data("fr", fr if os.environ.get("FRICTION_WHILE_PRESSING") else 0.); md.add_initialized_data("alpha", 1.); br = md.add_integral_large_sliding_contact_brick_raytracing("r", .3, "fr", "alpha", 0)
md.add_slave_contact_boundary_to_large_sliding_contact_brick(br, mi1, 12, "u1", "lam", "w1"); md.add_master_contact_boundary_to_large_sliding_contact_brick(br, mi2, 22, "u2", "w2")
D = mf1.basic_dof_on_region(11); xy = mf1.basic_dof_nodes()[:, D]; ndof = md.nbdof() if hasattr(md, "nbdof") else mf1.nbdof()+mf2.nbdof()
def reaction():
    v = gf.asm_generic(mi1, 1, w1.replace("Grad_u1", "Grad_u") if False else "Derivative_u1("+w1+")" if False else "((G*pow(Det(Id(2)+Grad_u1),-2/3)*((Id(2)+Grad_u1)-(Norm_sqr(Id(2)+Grad_u1)+1)/3*Inv(Id(2)+Grad_u1)'))+K*(Det(Id(2)+Grad_u1)-1)*Det(Id(2)+Grad_u1)*Inv(Id(2)+Grad_u1)'):Grad_Test_u1", -1, "u1", 1, mf1, md.variable("u1"), "G", 0, G, "K", 0, K); return v[D[0::2]].sum(), v[D[1::2]].sum()
frames, rows, its, status = [], [], 0, "completed"
def go(target, step, phase):
    """Move the top to target with adaptive steps."""
    global its, status
    s, start = 0., np.array(md.variable("top"), float).ravel(); d = step
    while s < 1-1e-9:
        d = min(d, 1-s); keep = {v: md.variable(v).copy() for v in ("u1", "u2", "lam")}; md.set_variable("top", start+(target-start)*(s+d))
        try: n, ok = md.solve("max_res", 1e-7, "max_iter", 30, "lsearch", "simplest", "alpha min", .3)[0:2]; ok = ok > 0 and n < 30
        except Exception as e: n, ok = 0, False; err = str(e)[:150]
        its += n
        if not ok:
            for v, x in keep.items(): md.set_variable(v, x)
            d /= 2
            if d < step/64: status = f"stopped in {phase} at {s:.3f}"; md.set_variable("top", start+(target-start)*s); return False
            continue
        s += d; frames.append((md.variable("u1").copy(), md.variable("u2").copy())); md.set_variable("w1", md.variable("u1")); md.set_variable("w2", md.variable("u2")); fx, fy = reaction(); t = np.array(md.variable("top")).ravel(); rows.append([phase, float(-t[1]), float(t[0]), float(-fy), float(fx), n]); print(phase, "press %.3f drag %.3f N %.5f T %.5f T/N %.4f its %d wall %.0f" % (-t[1], t[0], -fy, fx, fx/fy if fy else 0, n, time.time()-t0), flush=True); d = min(d*1.5, step)
    return True
if go(np.array([0., -press]), .02/press, "press"):
    md.set_variable("fr", fr)
    if drag > 0: go(np.array([drag, -press]), .025/drag, "drag")
# Local check: split the contact traction (per undeformed length) into parts normal and tangential to the deformed cylinder surface.
A = dict(select="u1"); F = "(Id(2)+Grad_u1)"; nn = f"Normalized(Inv({F})'*Normal)"; tn = f"(lam.{nn})"; tt = f"Norm(lam-(lam.{nn})*{nn})"
ev = lambda e: float(gf.asm_generic(mi1, 0, e, 12, "u1", 1, mf1, md.variable("u1"), "lam", 1, md.mesh_fem_of_variable("lam"), md.variable("lam")))
Pn, Pt, Pa = ev(tn), ev(tt), ev(f"abs({tn})"); print("LOCAL normal %.5f |normal| %.5f |tangential| %.5f ratio %.4f" % (Pn, Pa, Pt, Pt/Pa))
print("GETFEM", tag, status, "newton", its, "wall %.0f" % (time.time()-t0), "dofs", mf1.nbdof()+mf2.nbdof()); json.dump(dict(code="GetFEM 5.6", tag=tag, status=status, newton=its, wall=time.time()-t0, dofs=int(mf1.nbdof()+mf2.nbdof()), rows=rows), open(f"getfem_{tag}.json", "w"))
np.savez(f"getfem_{tag}.npz", x1=mf1.basic_dof_nodes(), x2=mf2.basic_dof_nodes(), u1=md.variable("u1"), u2=md.variable("u2"))

if os.environ.get("FRAMES"):                      # deformed shapes and strain size for the video
    out = {}
    for i, (m, mf) in enumerate(((m1, mf1), (m2, mf2)), 1):
        sl = gf.Slice(("none",), m, 2); dg = gf.MeshFem(m, 1); dg.set_classical_discontinuous_fem(1); out[f"p{i}"], out[f"t{i}"] = sl.pts(), np.asarray(sl.splxs(2)[0])
        out[f"u{i}"] = np.array([gf.compute_interpolate_on(mf, f[i-1], sl) for f in frames]); out[f"e{i}"] = np.array([gf.compute_interpolate_on(dg, np.sqrt((gf.compute_gradient(mf, f[i-1], dg)**2).sum(axis=(0, 1))), sl) for f in frames])
    np.savez_compressed(f"getfem_{tag}_frames.npz", **out)
