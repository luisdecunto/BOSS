"""GetFEM: heights with smooth slopes (HCT triangles of third order), places in the plane of second order. python sheet_gf.py [CELLS ALONG [ACROSS]]"""
import getfem as gf
from sheet import *
class Sheet:
    def __init__(s, nx, ny):
        m = s.m = gf.Mesh("regular simplices", np.linspace(0, 1, nx+1), np.linspace(0, .5, ny+1)); P = m.pts(); at = lambda i, k, a: m.set_region(i, m.faces_from_pid(np.where(np.isclose(P[k], a))[0])); at(1, 0, 1); at(2, 0, 0); at(3, 1, 0); fu, fw = gf.MeshFem(m, 1), gf.MeshFem(m, 1); fu.set_classical_fem(2); fw.set_fem(gf.Fem("FEM_HCT_TRIANGLE")); s.fu, s.fw = fu, fw; im = gf.MeshIm(m, gf.Integ("IM_HCT_COMPOSITE(IM_TRIANGLE(6))")); M = s.M = gf.Model("real"); [M.add_fem_variable(a, f) for a, f in (("u", fu), ("v", fu), ("w", fw))]; [M.add_initialized_data(a, [b]) for a, b in (("t", T), ("ca", C10), ("cb", C01))]
        for a, b in (("c11", "(sqr(1+Grad_u(1))+sqr(Grad_v(1))+sqr(Grad_w(1)))"), ("c22", "(sqr(Grad_u(2))+sqr(1+Grad_v(2))+sqr(Grad_w(2)))"), ("c12", "((1+Grad_u(1))*Grad_u(2)+Grad_v(1)*(1+Grad_v(2))+Grad_w(1)*Grad_w(2))"), ("J", "(c11*c22-sqr(c12))"), ("tr", "(c11+c22)"), ("tb", "(Hess_w(1,1)+Hess_w(2,2))"), ("jj", "(tr*tb-c11*Hess_w(1,1)-c22*Hess_w(2,2)-2*c12*Hess_w(1,2))"), ("db", "(Hess_w(1,1)*Hess_w(2,2)-sqr(Hess_w(1,2)))"), ("rr", "(2*sqr(jj)/(J*J*J)-2*db/sqr(J))")): M.add_macro(a, b)
        M.add_nonlinear_term(im, "t*(ca*(tr+1/J-3)+cb*(tr/J+J-3))+t*t*t/6/J*(ca*rr+cb*(tr*rr-2*tb*jj/sqr(J)+2*db))"); s.n = M.nbdof(); I = {a: M.interval_of_variable(a) for a in "uvw"}; s.u, s.v, s.w = (I[a][0]+np.arange(I[a][1]) for a in "uvw"); X = s.X = fu.basic_dof_nodes(); end, mid, low = np.isclose(X[0], 1), np.isclose(X[0], 0), np.isclose(X[1], 0); s.end = s.u[end]
        N = fw.basic_dof_nodes(); s.wfix = s.conditions(N, fw); s.free = np.setdiff1d(np.arange(s.n), np.r_[s.u[end], s.v[end], s.u[mid], s.v[low], s.w[s.wfix]])
    def conditions(s, N, fw):
        """values that must be zero: at the clamp height and slopes, on y = 0 the height and its slope along x, on x = 0 the slope along x. At every corner of a triangle: height, slope x, slope y; in the middle of a side: slope across"""
        n = fw.nbdof(); G = lambda x: np.isclose(x, 0); seen = {}
        for d in range(n): k = tuple(np.round(N[:, d], 9)); seen.setdefault(k, []).append(d)
        fix = []; s.heights = s.w[[D[0] for D in seen.values() if len(D) == 3]]
        for (x, y), D in seen.items():
            if len(D) == 3: h, sx, sy = D; fix += ([h, sx, sy] if G(x-1) else [])+([h, sx] if G(y) else [])+([sx] if G(x) else [])
            elif G(x-1) or G(x): fix += D
        return np.unique(fix).astype(int)
    def start(s, f):
        q = np.zeros(s.n); X = s.X; q[s.u] = .12*X[0]; q[s.v] = -.055*X[1]*(1-X[0]**8); h = 1e-6; N = s.fw.basic_dof_nodes(); g = lambda x, y: ((f(x+h, y)-f(x-h, y))/2/h, (f(x, y+h)-f(x, y-h))/2/h); a = f(*N); gx, gy = g(*N); seen = {}; w = np.zeros(s.fw.nbdof())
        for d in range(len(w)): seen.setdefault(tuple(np.round(N[:, d], 9)), []).append(d)
        for D in seen.values():
            if len(D) == 3: w[D] = a[D[0]], gx[D[0]], gy[D[0]]
        w[s.wfix] = 0; q[s.w] = w; return q
    def pull(s, q, e): q = q.copy(); old = q[s.end].mean(); q[s.u] += (e-old)*s.X[0]; q[s.end] = e; return q
    def system(s, q): M = s.M; M.to_variables(q); M.assembly("build_all"); K = M.tangent_matrix(); j, i = K.csc_ind(); return -M.rhs(), sp.csc_matrix((K.csc_val(), i, j), (s.n, s.n)).tocsr()
    def line(s, q): y = np.linspace(0, .5, 401); P = np.stack([0*y+1e-9, np.clip(y, 1e-9, .5-1e-9)]); return y+np.ravel(gf.compute_interpolate_on(s.fu, q[s.v], P)), np.ravel(gf.compute_interpolate_on(s.fw, q[s.w], P))
if __name__ == "__main__":
    nx = int(sys.argv[1]) if len(sys.argv) > 1 else 24; ny = int(sys.argv[2]) if len(sys.argv) > 2 else 44; s = Sheet(nx, ny); run(s, s.n)
