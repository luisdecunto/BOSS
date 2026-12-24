"""GetFEM: the flapping flag as in ../flag_flapping, then the heat on the same moving mesh, like ../fenicsx/flag_heat.py. Both with an own loop that keeps the factorised matrix until the iterations get slow.
python flag_heat.py MODE CELL_AT_THE_FLAG CELL_AT_THE_WALL TIME_STEP END [MEAN_OVER]       saves its state every 100 steps and goes on from there when started again"""
import os, sys, time
import getfem as gf, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from heat import *
gf.util("trace level", 0); gf.util("warning level", 0); mode = sys.argv[1]; hb, hw, dt, END = map(float, sys.argv[2:6]); MEAN = float(sys.argv[6]) if len(sys.argv) > 6 else 3.; bends = mode == "flag"; t0 = time.time(); TH, TAU = .5+dt, .51
g = make_mesh(mode, hb, hw); g.option.setNumber("Mesh.MshFileVersion", 2.2); g.write(mode+".msh"); g.finalize(); m = gf.Mesh("import", "gmsh", mode+".msh"); cv = {k: m.region(k)[0] for k in ((1, 2) if bends else (1,))}; rows = lambda c: np.array([c, 0*c-1]); m.set_region(101, rows(cv[1]))
if bends: m.set_region(102, rows(cv[2]))
of = m.outer_faces(); mp_ = np.array([m.pts(m.pid_in_faces(np.array([[c], [k]]))).mean(1) for c, k in of.T]); [m.set_region(r, of[:, w]) for r, w in ((201, (mp_[:, 1] < 1e-9) | (mp_[:, 1] > H-1e-9)), (202, mp_[:, 0] < 1e-9), (203, mp_[:, 0] > L-1e-9))]          # hot walls, inlet, outlet
mv, mp, mt, mi = gf.MeshFem(m, 2), gf.MeshFem(m, 1), gf.MeshFem(m, 1), gf.MeshIm(m, 5); mv.set_classical_fem(2); mp.set_classical_fem(1); mt.set_classical_fem(2); md = gf.Model("real"); md.add_fem_variable("v", mv); md.add_fem_variable("u", mv); md.add_filtered_fem_variable("p", mp, 101); [md.add_initialized_fem_data(q, mv, np.zeros(mv.nbdof())) for q in ("v0", "u0")]
F, F0 = "(Id(2)+Grad_u)", "(Id(2)+Grad_u0)"; J, J0, Fi, Fi0 = f"Det({F})", f"Det({F0})", f"Inv({F})", f"Inv({F0})"
def flow(v, Jq, Fq): A = f"(Grad_{v}*{Fq})"; return f"({RF}*{Jq}*(({A}*({v}-(u-u0)/{dt})).Test_v)+{Jq}*{MU}*(({A}+{A}'):(Grad_Test_v*{Fq})))"
def solid(Fq): E = f"(.5*({Fq}'*{Fq}-Id(2)))"; return f"(({Fq}*({2*MUS}*{E}+{LS}*Trace({E})*Id(2))):Grad_Test_v)"
md.add_nonlinear_term(mi, f"{RF}*({TH}*{J}+{1-TH}*{J0})*((v-v0).Test_v)/{dt}+{TH}*{flow('v', J, Fi)}+{1-TH}*{flow('v0', J0, Fi0)}-p*{J}*Trace(Grad_Test_v*{Fi})", 101); md.add_nonlinear_term(mi, f"-{J}*Trace(Grad_v*{Fi})*Test_p", 101)
if bends: md.add_nonlinear_term(mi, f"{RS}*((v-v0).Test_v)/{dt}+{TH}*{solid(F)}+{1-TH}*{solid(F0)}", 102); md.add_linear_term(mi, f"(u-u0-{dt}*({TH}*v+{1-TH}*v0)).Test_u", 102)
md.add_nonlinear_term(mi, f"1.6e-15*pow(element_size,-2)*(({F}-{Fi}'+log({J})*{Fi}'):Grad_Test_u)", 101)
Fm = "(Id(2)+.5*Grad_u+.5*Grad_u0)"; mean = f"({TAU}*Grad_T+{1-TAU}*Grad_T0)"; warm = f"Det({Fm})*((T-T0)/{dt}*Test_T+((Inv({Fm})'*{mean}).(.5*v+.5*v0-(u-u0)/{dt}))*Test_T+{AL}*(Inv({Fm})'*{mean}).(Inv({Fm})'*Grad_Test_T))"
y = mv.basic_dof_nodes(); nv = mv.nbdof(); on = lambda k: np.where(k)[0]
def body(q): c = np.hypot(q[0]-.2, q[1]-.2) < .0501; return (c | ((q[0] > .24) & (q[0] < .6+1e-9) & (np.abs(q[1]-.2) < .01+1e-9))) if mode == "plate" else c & (mode != "channel")
wal = lambda q: (q[1] < 1e-9) | (q[1] > H-1e-9); inl, out = y[0] < 1e-9, y[0] > L-1e-9; iv, iu, ip = (md.interval_of_variable(q) for q in "vup"); n = iv[1]+iu[1]+ip[1]; fixed = np.zeros(n, bool); fixed[iv[0]+on(body(y) | wal(y) | inl)] = True; fixed[iu[0]+(on(body(y) | wal(y) | inl | out) if bends else np.arange(nv))] = True; free = on(~fixed); gin = np.zeros(nv); gin[0::2] = 6*U*y[1, 0::2]*(H-y[1, 0::2])/H**2; gin *= inl; tip = int(np.hypot(y[0]-.6, y[1]-.2).argmin()//2*2)
yt = mt.basic_dof_nodes(); nt = mt.nbdof(); hot, cold = on(wal(yt)), on((yt[0] < 1e-9) & ~wal(yt)); inside = np.zeros(nt, bool); inside[np.unique(np.concatenate([mt.basic_dof_from_cvid(int(c))[0] for c in cv[1]]))] = True; ft = np.setdiff1d(on(inside), np.r_[hot, cold]); assert np.allclose(yt, y[:, 0::2])
csc = lambda A, k: sp.csc_matrix((np.ravel(A.csc_val()), *A.csc_ind()[::-1]), shape=(k, k))
class Keep:
    """Newton with an old matrix as long as it converges fast"""
    lu, made, its = None, 0, 0
    def __init__(s, matrix, rest, free, size): s.matrix, s.rest, s.free, s.size = matrix, rest, free, size
    def make(s): A = s.matrix()[s.free][:, s.free].tocsr(); s.r = 1/np.abs(A).max(1).toarray().ravel(); s.lu = splu((sp.diags(s.r)@A).tocsc()); s.made += 1
    def step(s, x, put):
        last = np.inf; put(x)
        if s.lu is None: s.make()
        for k in range(40):
            d = s.lu.solve(s.r*s.rest()[s.free]); x[s.free] += d; put(x); s.its += 1; e = s.size(d)
            if not np.isfinite(e) or e > 1e9: raise SystemExit(f"no solution at t = {t}")
            if e < 1: return
            if e > .3*last or k > 5 and k % 6 == 0: s.make(); last = np.inf
            else: last = e
        raise SystemExit(f"no solution at t = {t}")
def size(d): q = np.zeros(n); q[free] = d; return max(np.abs(q[iv[0]:iv[0]+nv]).max()/1e-5, np.abs(q[iu[0]:iu[0]+nv]).max()/1e-7)
def mat(): md.assembly("build_matrix"); return csc(md.tangent_matrix(), n)
def rest(): md.assembly("build_rhs"); return np.ravel(md.rhs())
def put(x): [md.set_variable(q, x[i[0]:i[0]+i[1]]) for q, i in (("v", iv), ("u", iu), ("p", ip))]
args = lambda: ("T", 1, mt, T, "T0", 0, mt, Told, *(z for q in ("v", "v0", "u", "u0") for z in (q, 0, mv, md.variable(q)))); heat = lambda k: gf.asm_generic(mi, k, warm, 101, *args()); T = np.zeros(nt); T[hot] = 1; Told = T.copy()
S, G = Keep(mat, rest, free, size), Keep(lambda: csc(heat(2), nt), lambda: -np.ravel(heat(1)), ft, lambda d: np.abs(d).max()/1e-7); weight = np.ravel(gf.asm_generic(mi, 1, "Test_T", 201, "T", 1, mt, T))[hot]
tri = np.array([mt.basic_dof_from_cvid(int(c))[0] for c in cv[1]]); tri = np.concatenate([tri[:, k] for k in ([0, 1, 3], [1, 2, 4], [3, 4, 5], [1, 4, 3])]); Q = Heat(yt[0, hot], weight); x, xp, hist, k0, shots, every = np.zeros(n), np.zeros(n), [], 0, [], max(1, round(.02/dt)); state = mode+"_state.npz"
if os.path.exists(state): d = np.load(state, allow_pickle=True); x, xp, T, hist, k0 = d["x"], d["xp"], d["T"], d["hist"].tolist(), int(d["k"]); shots = list(d["shots"]); Q = d["Q"].item(); print("goes on at", k0*dt, flush=True)
print("cells", len(m.cvid()), "unknowns", len(free)+len(ft), flush=True); before = hist[-1][3] if hist else 0.
for k in range(k0+1, int(round(END/dt))+1):
    t = k*dt; md.set_variable("v0", x[iv[0]:iv[0]+nv]); md.set_variable("u0", x[iu[0]:iu[0]+nv]); new = 2*x-xp; xp = x; x = new; x[iv[0]:iv[0]+nv][on(inl)] = (gin*ramp(t))[on(inl)]; S.step(x, put); Told = T.copy()
    def keepT(z): global T; T = z
    G.step(T.copy(), keepT); vv, uu = x[iv[0]:iv[0]+nv].reshape(-1, 2), x[iu[0]:iu[0]+nv].reshape(-1, 2); hist.append([t, uu[tip//2, 0], uu[tip//2, 1], before+time.time()-t0])
    if k % every == 0 and t > END-MEAN:
        r = np.ravel(heat(1))[hot]/AL; dp = float(np.ravel(gf.asm("generic", mi, 0, "p", 202, md))[0]-np.ravel(gf.asm("generic", mi, 0, "p", 203, md))[0]); Q.add(t, yt.T+uu, tri, vv[:, 0], T, r, dp)
        if t > END-1.1: shots.append(np.r_[t, vv.ravel(), uu.ravel(), T].astype("f4"))
    if k % 100 == 0: np.savez("new_"+state, x=x, xp=xp, T=T, hist=np.array(hist), k=k, shots=np.array(shots), Q=np.array(Q, dtype=object)); os.replace("new_"+state, state); print(f"t {t:.2f} tip {1e3*uu[tip//2, 1]:.1f} mm, iterations {S.its} {G.its}, matrices {S.made} {G.made}, Nu {Q.tot[-1] if Q.tot else 0:.3f}, {time.time()-t0:.0f} s", flush=True)
h = np.array(hist); l = h[h[:, 0] > END-1.6]; per = period_of(l[:, 0], l[:, 2]) if bends else None; r = Q.result(per); r.update(unknowns=len(free)+len(ft), frequency=1/per if per else None, swing=float((l[:, 2].max()-l[:, 2].min())/2/D), wall=float(h[-1, 3]), tip_t=h[::2, 0].tolist(), tip_y=h[::2, 2].tolist()); json.dump(r, open(f"{mode}.json", "w")); print("RESULT", mode, {a: b for a, b in r.items() if not isinstance(b, list)}, r["nusselt_halves"])
np.savez_compressed(f"fields_{mode}.npz", x=yt.T, tri=tri, shots=np.array(shots), flag=yt.T[np.unique(np.concatenate([mt.basic_dof_from_cvid(int(c))[0] for c in cv[2]]))] if bends else np.zeros((0, 2)))
