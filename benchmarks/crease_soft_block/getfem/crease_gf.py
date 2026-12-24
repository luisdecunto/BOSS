"""GetFEM: quadratic triangles with linear pressure, contact by stiff springs. python crease_gf.py"""
import getfem as gf, scipy.sparse as sp, scipy.sparse.linalg as sl
from crease import *
gf.util("trace level", 0); gf.util("warning level", 0); mesh("block").finalize(); m = gf.Mesh("import", "gmsh", "block.msh"); mu, mp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_classical_fem(1); mi, mc = gf.MeshIm(m, 4), gf.MeshIm(m, 8); f = m.outer_faces_with_direction([0, 1], .1); m.set_region(1, f)
X, Q = mu.basic_dof_nodes().T, mp.basic_dof_nodes().T; n, N = len(X), len(X)+len(Q); near = lambda a, b: abs(a-b) < 1e-9; c = np.arange(n) % 2; left, right, low, seg = (np.where(q)[0] for q in ((c == 0) & near(X[:, 0], 0), (c == 0) & near(X[:, 0], W), (c == 1) & near(X[:, 1], -H), (c == 0) & near(X[:, 1], 0) & (X[:, 0] > 1e-9) & (X[:, 0] < FOLD+1e-9))); hold = np.r_[left, right, low, seg]; free = np.setdiff1d(np.arange(N), hold)
z = np.zeros(N); z[n:] = 1.; NOW = [0.]; F = "(Id(2)+Grad_u)"; SHAPE = f"0.5*(Norm_sqr{F}-2)"; VOL = f"p*(Det{F}-1)"; TOUCH = f"-{STIFF}*pos_part(-X(1)-u(1))*Test_u(1)"
class State:                                                 # the values of the unknowns, and the parts of the equations at them
    def __init__(s): s.md = gf.Model("real"); s.md.add_fem_variable("u", mu); s.md.add_fem_variable("p", mp); s.md.add_nonlinear_term(mi, SHAPE+"-"+VOL); s.md.add_nonlinear_term(mc, TOUCH, 1); s.iu, s.ip = (s.md.interval_of_variable(v) for v in "up")
    def build(s, z):
        s.md.set_variable("u", z[:n]); s.md.set_variable("p", z[n:]); s.md.assembly("build_all"); K = s.md.tangent_matrix(); K.to_csc(); a, i = K.csc_ind(); order = np.r_[np.arange(s.iu[0], s.iu[0]+s.iu[1]), np.arange(s.ip[0], s.ip[0]+s.ip[1])]; return np.array(s.md.rhs())[order], sp.csc_matrix((K.csc_val(), i, a), shape=(N, N))[order][:, order]
S = State()
def newton(e, d):
    global z
    old = z.copy(); a = NOW[0]; z = z.copy(); z[:n:2] -= (e-a)*X[::2, 0]; z[1:n:2] += (rise(e)-rise(a))*(X[1::2, 1]/H+1); z[n:] += 1/(1-e)**2-1/(1-a)**2; v = np.r_[0*left, 0*right-e*W, 0*low, -X[seg, 0]*(d+(1-d)*e)]
    for i in range(25):
        r, K = S.build(z); g = v-z[hold]; r[hold] = g; b = np.abs(r).max()
        if not np.isfinite(b) or b > 1e4: break
        if b < 1e-8: NOW[0] = e; return True
        s = np.zeros(N); s[hold] = g; s[free] = sl.spsolve(K[free][:, free], r[free]-K[free][:, hold]@g); z += s
    z = old; return False
def energy(): return float(gf.asm_generic(mi, 0, SHAPE, -1, "u", 1, mu, z[:n]))
print("unknowns", N, flush=True); assert (X[::2] == X[1::2]).all()
if __name__ == "__main__": out, go = drive(newton, energy); json.dump(dict(out, unknowns=N), open("crease.json", "w"))
