"""A finger pushes into a ping-pong ball. The dent is round at first; when it gets deeper, it gets corners. Shared by the tools: the exact round dent and its stability, the steps, the comparison.
Shallow shell of a sphere: radius 1, thickness T, stresses in units of E. ex = u,x + w + w,x^2/2, ey = v,y + w + w,y^2/2, g = u,y + v,x + w,x w,y (w outwards). The shell is a round cap whose edge is held. The softest waves reach far out, so the size of the cap matters: SIZE is its radius in natural lengths, the same for the exact solution and the tools.
Everything depends on depth / thickness alone: force x radius / (E thickness^3) is the same for every thin ball."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from numpy.polynomial import chebyshev
NU, T = .3, .01; K12 = 12*(1-NU**2); LEN = T**.5/K12**.25; SIZE = 20.; HALF = SIZE*LEN; CELL = float(os.environ.get("CELL", .55)); DEEP = float(os.environ.get("DEEP", 40))          # LEN: natural length of the dent; radius of the cap; size of the cells at the dent; last depth, in thicknesses
def triangles():
    """triangles on a disc, finer where the dent is, with a node under the finger"""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.occ; d = g.addDisk(0, 0, 0, SIZE, SIZE); c = g.addPoint(0, 0, 0); g.synchronize(); gmsh.model.mesh.embed(0, [c], 2, d); f = gmsh.model.mesh.field; f.add("MathEval", 1); f.setString(1, "F", f"{CELL}*(0.75+0.25*min(sqrt(x*x+y*y)/3,1)+0.28*max(sqrt(x*x+y*y)-9.5,0))"); f.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]; gmsh.model.mesh.generate(2); tag, x, _ = gmsh.model.mesh.getNodes(); x = np.array(x).reshape(-1, 3)[:, :2]*LEN; new = np.zeros(int(max(tag))+1, int); new[np.array(tag, int)] = np.arange(len(tag)); t = new[np.array(gmsh.model.mesh.getElementsByType(2)[1], int)].reshape(-1, 3); gmsh.finalize(); a = x[t]; c = (a[:, 1, 0]-a[:, 0, 0])*(a[:, 2, 1]-a[:, 0, 1])-(a[:, 1, 1]-a[:, 0, 1])*(a[:, 2, 0]-a[:, 0, 0]); t[c < 0] = t[c < 0][:, ::-1]; np.savez("mesh.npz", x=x, t=t); print("points", len(x), "cells", len(t))
def factor(K): return sl.splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.01, options=dict(SymmetricMode=True)).solve
class Exact:
    """round dent (Reissner's equations, Chebyshev points), then the lowest eigenvalue for waves with m corners"""
    def __init__(s, n=100, L=SIZE):
        x = np.cos(np.pi*np.arange(n+1)/n); c = np.r_[2, np.ones(n-1), 2]*(-1)**np.arange(n+1); X = np.tile(x, (n+1, 1)).T; D = np.outer(c, 1/c)/(X-X.T+np.eye(n+1)); s.D = -2/L*(D-np.diag(D.sum(1))); s.r = L*(1-x)/2; s.n = n; s.R = np.diag(np.r_[0, 1/s.r[1:]]); k = np.arange(0, n+1, 2); s.w = np.array([sum((1 if j in (0, n) else 2)/(1-j*j)*np.cos(j*np.pi*i/n) for j in k) for i in range(n+1)])*L/n; s.w[[0, -1]] /= 2
    def path(s, depth):
        n, r, D, R = s.n, s.r, s.D, s.R; q, k = 1/np.sqrt(K12), 1/K12; I = np.eye(n+1); A = D@D+R@D-R@R; b, p, F, out = np.zeros(n+1), np.zeros(n+1), 0., []
        want = set(np.round(depth, 9)); grid = np.unique(np.round(np.r_[depth, np.arange(.5, max(depth), .5)], 9))          # small steps on the way, or it jumps to another solution
        for d in grid:
            for _ in range(40):
                f = np.r_[k*(r*(A@b))-p*(b-q*r)+F, r*(A@p)+b*(b/2-q*r), s.w@b-d]; J = np.block([[k*np.diag(r)@A-np.diag(p), -np.diag(b-q*r), np.ones((n+1, 1))], [np.diag(b-q*r), np.diag(r)@A, np.zeros((n+1, 1))], [s.w[None], np.zeros((1, n+2))]]); far = D[n]-NU*I[n]/r[n]
                for row, v, val in ((0, np.r_[I[0], np.zeros(n+2)], b[0]), (n, np.r_[I[n], np.zeros(n+2)], b[n]), (n+1, np.r_[np.zeros(n+1), I[0], 0], p[0]), (2*n+1, np.r_[np.zeros(n+1), far, 0], far@p)): J[row], f[row] = v, val
                z = np.linalg.solve(J, -f); b, p, F = b+z[:n+1], p+z[n+1:-1], F+z[-1]
                if np.abs(z).max() < 1e-10: break
            if d in want: out.append((float(d), float(2*np.pi*F*np.sqrt(K12)), b.copy(), p.copy()))
        return out
    def lowest(s, b, p, m, N=160):
        """lowest eigenvalue of the energy's second variation for waves with m corners. Along r: w from cubic pieces, u and v quadratic, more cells near the finger; the edge is held"""
        import scipy.linalg as la
        L = s.r[-1]; fit = lambda v: chebyshev.Chebyshev.fit(s.r, v, len(v)-1, domain=[0, L]); c = 1/np.sqrt(K12); X = L*np.linspace(0, 1, N+1)**1.3; g, gw = np.polynomial.legendre.leggauss(5); h = np.diff(X); x = X[:-1, None]+h[:, None]*(1+g)/2; z = (1+g)/2; weight = h[:, None]*gw/2*x; slope, P = fit(b)(x), fit(p); Nr, Nt = P(x)/x, P.deriv()(x)
        H = np.array([1-3*z**2+2*z**3, z-2*z**2+z**3, 3*z**2-2*z**3, z**3-z**2]); H1 = np.array([6*z**2-6*z, 1-4*z+3*z**2, 6*z-6*z**2, 3*z**2-2*z]); H2 = np.array([12*z-6, 6*z-4, 6-12*z, 6*z-2]); Q = np.array([(1-z)*(1-2*z), 4*z*(1-z), z*(2*z-1)]); Q1 = np.array([4*z-3, 4-8*z, 4*z-1]); o = 2*(2*N+1); n = o+2*(N+1); K, M = np.zeros((n, n)), np.zeros((n, n))
        for i in range(N):
            sc = np.array([1, h[i], 1, h[i]])[:, None]; W, W1, W2 = H*sc, H1*sc/h[i], H2*sc/h[i]**2; q, q1 = Q, Q1/h[i]; r, a, f = x[i], slope[i], weight[i]; O = np.zeros((3, 5)); S = lambda u, v, w: np.vstack([u, v, w]); er, et, ga = S(q1, O, c*W+a*W1), S(q/r, m*q/r, c*W), S(-m*q/r, q1-q/r, -m*a*W/r); kr, kt, kx = S(O, O, W2), S(O, O, W1/r-m*m*W/r**2), S(O, O, -m*(W1/r-W/r**2)); d1, d2, d0 = S(O, O, W1), S(O, O, m*W/r), S(O, O, W); E = lambda a, b, k=1.: (a*(f*k))@b.T
            I = np.r_[2*i+np.arange(3), 2*N+1+2*i+np.arange(3), o+2*i+np.arange(4)]; K[np.ix_(I, I)] += (E(er, er)+E(et, et)+NU*(E(er, et)+E(et, er)))/(1-NU**2)+E(ga, ga)/2/(1+NU)+(E(kr, kr)+E(kt, kt)+NU*(E(kr, kt)+E(kt, kr))+2*(1-NU)*E(kx, kx))/K12+E(d1, d1, Nr[i])+E(d2, d2, Nt[i]); M[np.ix_(I, I)] += E(d0, d0)
        k = np.setdiff1d(np.arange(n), [2*N, 4*N+1, o+2*N, o+2*N+1, o, 0, 2*N+1, o+1]); K, M, w = K[np.ix_(k, k)], M[np.ix_(k, k)], k >= o; A = K[np.ix_(w, w)]-K[np.ix_(w, ~w)]@np.linalg.solve(K[np.ix_(~w, ~w)], K[np.ix_(~w, w)]); return float(la.eigh((A+A.T)/2, M[np.ix_(w, w)], eigvals_only=True, subset_by_index=[0, 0])[0])
    def corners(s):
        """depth at which the round dent becomes unstable, for 2 to 5 corners"""
        o = s.path(np.r_[np.arange(1, 12), np.arange(12, 22.1, .5)]); out = {}
        for m in (2, 3, 4, 5):
            v = np.array([(d, s.lowest(b, p, m)) for d, _, b, p in o if d >= 12]); i = np.where((v[:-1, 1] > 0) & (v[1:, 1] <= 0))[0]; out[m] = float(np.interp(0, -v[i[0]:i[0]+2, 1], v[i[0]:i[0]+2, 0])) if len(i) else None
        return out
def dents(x, y, amp=.01):                                    # tiny unevenness, share of the thickness, so that the ball can choose where its corners go
    g = np.random.default_rng(5); z = 0*x
    for _ in range(40): a, b, c, d = g.normal(size=4); z = z+a*np.cos((b*x+c*y)/LEN*.6+6*d)
    return amp*T*z/12*np.exp(-((x*x+y*y)/(9*LEN)**2)**3)
def press(s, depths, eig=False, look=None):
    """s: shell with s.system(q), s.free, s.tip (the unknown under the finger), s.mass. Push the tip in step by step."""
    q = np.zeros(s.n); keep = np.setdiff1d(s.free, [s.tip]); last, d0, out = np.zeros(s.n), 0., []; todo = list(depths); drag = 0 if eig else 2e-3*T*s.mass; guess = None
    while todo:
        d = todo[0]; z = q+last*(d-d0); z[s.fixed] = 0; z[s.tip] = -d*T; ok = False; old = None
        for it in range(25):
            r, K = s.system(z); r = r+drag@(z-q)/max(d-d0, 1e-9)*.2 if not eig else r; A = (K+drag*.2/max(d-d0, 1e-9) if not eig else K)[keep][:, keep]; n = np.abs(r[keep]).max()
            if it and (n < 1e-11*T or step < 1e-8*T): ok = True; break
            if it > 6 and n > 1e3*old: break
            old = n if old is None else min(old, n); u = factor(A)(r[keep]); step = np.abs(u[s.isw(keep)]).max(); z[keep] -= u*min(1., 1.5*T/max(step, 1e-30))
        if not ok:
            if d-d0 < 1e-3: print("stuck at", d0); break
            todo.insert(0, (d+d0)/2); continue
        last = (z-q)/(d-d0); q, d0 = z, d; todo.pop(0); e = None
        if eig and d >= 14:
            M = s.mass[keep][:, keep]; w = sl.eigsh(K[keep][:, keep], k=4, M=M, sigma=0, OPinv=sl.LinearOperator(M.shape, factor(K[keep][:, keep])), which="LM")[0]; e = float(np.sort(w)[0]/T)
        out.append((d, -float(r[s.tip])/T**3, e)); look and look(d, q, out[-1])
    return out, q
def corners_of(s, q):
    """corners of the dent: strongest wave around on the ring where it is steepest"""
    a = np.linspace(0, 2*np.pi, 181)[:-1]; R = np.linspace(2, 11, 60)*LEN; w = np.array([s.at(q, r*np.cos(a), r*np.sin(a)) for r in R]); f = np.abs(np.fft.rfft(w, axis=1)); m = f[:, 2:9].max(0); return int(np.argmax(m)+2), float(m.max()/90/T)
def run(make):
    t0 = time.time(); X = Exact(); s = make(); pic = []; P, _ = press(s, np.r_[.02, 1, 2.5, 5, 7.5, 10, 12, 13, 14, 14.5, 15, 15.5, 16, 16.5, 17, 18], True); P = np.array([(a, b, np.nan if e is None else e) for a, b, e in P]); print(P, "%.0f s" % (time.time()-t0), flush=True); i = np.where((P[:-1, 2] > 0) & (P[1:, 2] <= 0))[0]; first = float(P[i[0], 0]+(P[i[0]+1, 0]-P[i[0], 0])*P[i[0], 2]/(P[i[0], 2]-P[i[0]+1, 2])) if len(i) else None; ex = X.path(P[:, 0]); c = X.corners()
    d = dict(stiffness=float(P[0, 1]/P[0, 0]), stiffness_exact=ex[0][1]/ex[0][0], reissner=4/np.sqrt(3*(1-NU**2)), force10=float(P[5, 1]), force10_exact=ex[5][1], first=first, first_exact=min(v for v in c.values() if v), others=c, unknowns=s.n); print("RESULT", d, flush=True)
    s.dent(dents); g = np.linspace(-1, 1, 121)*11*LEN; GX, GY = np.meshgrid(g, g)
    def look(d, q, o): c = corners_of(s, q); pic.append((d, o[1], c[0], c[1], s.at(q, GX.ravel(), GY.ravel()).reshape(GX.shape).astype("f4"))); print(f"depth {d:.2f}, force {o[1]:.4f}, corners {c[0]} (size {c[1]:.3f}), {time.time()-t0:.0f} s", flush=True)
    press(s, np.r_[1, np.arange(2.5, DEEP+.1, 1.25)], False, look); at = lambda x: float(np.interp(x, [p[0] for p in pic], [p[1] for p in pic])); n = lambda x: int(pic[int(np.abs(np.array([p[0] for p in pic])-x).argmin())][2]); d.update(corners20=n(20), corners40=n(DEEP), force20=at(20), force40=at(DEEP), depth=[p[0] for p in pic], force=[p[1] for p in pic], corners=[p[2] for p in pic], size=[p[3] for p in pic], round=[[a, b] for a, b, _, _ in X.path(np.arange(.5, DEEP+.1, .5))], wall=time.time()-t0); json.dump(d, open("ball.json", "w")); np.savez_compressed("fields.npz", x=g/LEN, depth=d["depth"], w=np.array([p[4] for p in pic])/T); print("RESULT", {k: v for k, v in d.items() if not isinstance(v, (list, dict))}, flush=True)
if __name__ == "__main__": triangles()
