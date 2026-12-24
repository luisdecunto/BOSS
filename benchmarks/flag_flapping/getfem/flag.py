"""GetFEM: Turek-Hron FSI2, liquid, beam and moving mesh in one system, like ../fenicsx/flag.py. Own Newton loop: the matrix is factorised only when the iterations get slow.
python flag.py CELL_AT_THE_BEAM TIME_STEP END       saves its state every 100 steps and goes on from there when started again"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import json, time
import getfem as gf, gmsh, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
gf.util("trace level", 0); gf.util("warning level", 0); hb, dt, END = map(float, sys.argv[1:4]); t0 = time.time(); U, RS, MUS, RF, MU = 1., 1e4, .5e6, 1e3, 1.; LS = 4*MUS; TH = .5+dt
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; r = o.addRectangle(0, 0, 0, 2.5, .41); c = o.addDisk(.2, .2, 0, .05, .05); ch, _ = o.cut([(2, r)], [(2, c)]); b = o.addRectangle(.22, .19, 0, .38, .02); bm, _ = o.cut([(2, b)], [(2, o.addDisk(.2, .2, 0, .05, .05))]); _, pm = o.fragment(ch, bm); o.synchronize()
sol = [t for _, t in pm[1]]; flu = [t for _, t in gmsh.model.getEntities(2) if t not in sol]; gmsh.model.addPhysicalGroup(2, flu, 1); gmsh.model.addPhysicalGroup(2, sol, 2); near = {abs(t) for _, t in gmsh.model.getBoundary([(2, q) for q in sol], oriented=False)} | {t for d, t in gmsh.model.getEntities(1) if gmsh.model.getType(d, t) != "Line"}
f = gmsh.model.mesh.field; f.add("Distance", 1); f.setNumbers(1, "CurvesList", sorted(near)); f.setNumber(1, "Sampling", 200); f.add("MathEval", 2); f.setString(2, "F", f"Min({hb}+0.12*F1,0.04)"); f.setAsBackgroundMesh(2); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]
gmsh.model.mesh.generate(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write("fsi.msh"); gmsh.finalize(); m = gf.Mesh("import", "gmsh", "fsi.msh"); cv = {k: m.region(k)[0] for k in (1, 2)}; rows = lambda c: np.array([c, 0*c-1]); m.set_region(101, rows(cv[1])); m.set_region(102, rows(cv[2]))
mv, mp, mi = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshIm(m, 5); mv.set_classical_fem(2); mp.set_classical_fem(1); md = gf.Model("real"); md.add_fem_variable("v", mv); md.add_fem_variable("u", mv); md.add_filtered_fem_variable("p", mp, 101); [md.add_initialized_fem_data(q, mv, np.zeros(mv.nbdof())) for q in ("v0", "u0")]
F, F0 = "(Id(2)+Grad_u)", "(Id(2)+Grad_u0)"; J, J0, Fi, Fi0 = f"Det({F})", f"Det({F0})", f"Inv({F})", f"Inv({F0})"
def flow(v, Jq, Fq): L = f"(Grad_{v}*{Fq})"; return f"({RF}*{Jq}*(({L}*({v}-(u-u0)/{dt})).Test_v)+{Jq}*{MU}*(({L}+{L}'):(Grad_Test_v*{Fq})))"
liquid = f"{RF}*({TH}*{J}+{1-TH}*{J0})*((v-v0).Test_v)/{dt}+{TH}*{flow('v', J, Fi)}+{1-TH}*{flow('v0', J0, Fi0)}-p*{J}*Trace(Grad_Test_v*{Fi})"
def solid(Fq): E = f"(.5*({Fq}'*{Fq}-Id(2)))"; return f"(({Fq}*({2*MUS}*{E}+{LS}*Trace({E})*Id(2))):Grad_Test_v)"
md.add_nonlinear_term(mi, liquid, 101); md.add_nonlinear_term(mi, f"-{J}*Trace(Grad_v*{Fi})*Test_p", 101); md.add_nonlinear_term(mi, f"{RS}*((v-v0).Test_v)/{dt}+{TH}*{solid(F)}+{1-TH}*{solid(F0)}", 102)
md.add_linear_term(mi, f"(u-u0-{dt}*({TH}*v+{1-TH}*v0)).Test_u", 102); md.add_nonlinear_term(mi, f"1.6e-15*pow(element_size,-2)*(({F}-{Fi}'+log({J})*{Fi}'):Grad_Test_u)", 101)          # beam moves with its speed; the mesh in the liquid follows like rubber
y = mv.basic_dof_nodes(); nv = mv.nbdof(); on = lambda k: np.where(k)[0]; cyl = np.hypot(y[0]-.2, y[1]-.2) < .0501; wall = (y[1] < 1e-9) | (y[1] > .41-1e-9); inl, out = y[0] < 1e-9, y[0] > 2.5-1e-9; iv, iu, ip = (md.interval_of_variable(q) for q in "vup"); n = iv[1]+iu[1]+ip[1]; fixed = np.zeros(n, bool); fixed[iv[0]+on(cyl | wall | inl)] = True; fixed[iu[0]+on(cyl | wall | inl | out)] = True; free = on(~fixed)
g = np.zeros(nv); g[0::2] = 1.5*U*4*y[1, 0::2]*(.41-y[1, 0::2])/.1681; g *= inl; body = cyl.copy(); body[np.unique(np.concatenate([mv.basic_dof_from_cvid(int(c))[0] for c in cv[2]]))] = True; tip = int(np.hypot(y[0]-.6, y[1]-.2).argmin()//2*2)
def matrix(): md.assembly("build_matrix"); T = md.tangent_matrix(); jc, ir = T.csc_ind(); return sp.csc_matrix((np.ravel(T.csc_val()), ir, jc), shape=(n, n))
class Solver:
    lu, made, its = None, 0, 0
    def make(s): A = matrix()[free][:, free].tocsr(); s.r = 1/np.abs(A).max(1).toarray().ravel(); s.lu = splu((sp.diags(s.r)@A).tocsc()); s.made += 1
    def step(s, x):                                         # Newton with an old matrix as long as it converges fast; x is the first guess, changed in place
        fresh, last = False, np.inf
        if s.lu is None: put(x); s.make(); fresh = True
        for k in range(40):
            put(x); md.assembly("build_rhs"); d = s.lu.solve(s.r*np.ravel(md.rhs())[free]); x[free] += d; s.its += 1; full = np.zeros(n); full[free] = d; dv, du = np.abs(full[iv[0]:iv[0]+nv]).max(), np.abs(full[iu[0]:iu[0]+nv]).max(); size = max(dv/1e-5, du/1e-7)
            if not np.isfinite(size) or size > 1e9: raise SystemExit(f"no solution at t = {t}")
            if size < 1: put(x); return
            if size > .3*last or k > 5 and k % 6 == 0: put(x); s.make(); last = np.inf
            else: last = size
        raise SystemExit(f"no solution at t = {t}")
def put(x): [md.set_variable(q, x[i[0]:i[0]+i[1]]) for q, i in (("v", iv), ("u", iu), ("p", ip))]
def forces(): r = np.ravel(gf.asm("generic", mi, 1, liquid, 101, md))[iv[0]:iv[0]+nv]; return -r[0::2][body[0::2]].sum(), -r[1::2][body[1::2]].sum()
S, x, xp, hist, k0, shots = Solver(), np.zeros(n), np.zeros(n), [], 0, []
if os.path.exists("state.npz"): d = np.load("state.npz", allow_pickle=True); x, xp, hist, k0 = d["x"], d["xp"], d["hist"].tolist(), int(d["k"]); shots = list(np.load("shots.npy")) if os.path.exists("shots.npy") else []; print("goes on at", k0*dt, flush=True)
print("cells", len(m.cvid()), "unknowns", n, flush=True); N = int(round(END/dt)); before = hist[-1][5] if hist else 0.
for k in range(k0+1, N+1):
    t = k*dt; md.set_variable("v0", x[iv[0]:iv[0]+nv]); md.set_variable("u0", x[iu[0]:iu[0]+nv]); new = 2*x-xp; xp = x; x = new; s_ = .5*(1-np.cos(np.pi*t/2)) if t < 2 else 1.; x[iv[0]:iv[0]+nv][on(inl)] = (g*s_)[on(inl)]; S.step(x); fx, fy = forces(); hist.append([t, x[iu[0]+tip], x[iu[0]+tip+1], fx, fy, before+time.time()-t0])
    if t > END-1.1 and k % max(1, round(.02/dt)) == 0: shots.append(np.r_[t, x[iv[0]:iv[0]+nv], x[iu[0]:iu[0]+nv]].astype("f4"))
    if k % 100 == 0 or k == N: np.savez("state_new.npz", x=x, xp=xp, hist=np.array(hist), k=k); os.replace("state_new.npz", "state.npz"); np.save("shots.npy", np.array(shots))
    if k % 20 == 0: print(f"t {t:.2f} tip {1e3*hist[-1][2]:.2f} mm drag {fx:.1f} lift {fy:.1f} iterations {S.its} matrices {S.made} {time.time()-t0:.0f} s", flush=True)
h = np.array(hist); L = h[h[:, 0] > h[-1, 0]-1.5]; ma = lambda c: ((L[:, c].max()+L[:, c].min())/2, (L[:, c].max()-L[:, c].min())/2); q = L[:, 2]-ma(2)[0]; w = np.where((q[:-1] < 0) & (q[1:] >= 0))[0]; zc = L[w, 0]-q[w]*dt/(q[w+1]-q[w])
r = dict(unknowns=n, dt=dt, uy_mm=[1e3*a for a in ma(2)], ux_mm=[1e3*a for a in ma(1)], drag=ma(3), lift=ma(4), freq=float(1/np.diff(zc).mean()) if len(zc) > 1 else None, iterations=S.its, matrices=S.made, wall=h[-1, 5], t=h[::2, 0].tolist(), uy=h[::2, 2].tolist(), fx=h[::2, 3].tolist()); json.dump(r, open("flag.json", "w"), default=float); print("RESULT", {a: b for a, b in r.items() if a not in ("t", "uy", "fx")}); np.savez("fields_flag.npz", x=y[:, 0::2].T, tri=np.array([mv.basic_dof_from_cvid(int(c))[0][0::2]//2 for c in m.cvid()]), solid=np.isin(m.cvid(), cv[2]), shots=np.array(shots), nv=nv)
