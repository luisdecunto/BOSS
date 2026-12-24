"""A second opinion without any mesh: Ritz's own method of 1909, but with Legendre polynomials up to degree 30 instead of six beam shapes, sorted by symmetry. Gives the frequencies to about nine digits. python ritz.py"""
import json, sys
import numpy as np
from numpy.polynomial import legendre as L
from scipy.linalg import eigh
def tones(nu, parity, sign, deg=30):
    """parity 0: even about both middle lines, 1: odd, 2: even in x and odd in y; sign +1 or -1: symmetry about the diagonal (not for 2)"""
    x, w = L.leggauss(deg+4); a = [k for k in range(deg+1) if k % 2 == (parity == 1)]; b = [k for k in range(deg+1) if k % 2 == (parity > 0)]; P = lambda k, d: L.legval(2*0+x, L.legder(np.eye(deg+1)[k]*np.sqrt(2*k+1), d) if d else np.eye(deg+1)[k]*np.sqrt(2*k+1))*2**d; T = lambda ks, i, j: np.array([[np.sum(w/2*P(p, i)*P(q, j)) for q in ks] for p in ks])          # side 1; functions of unit size
    A, B = [{(i, j): T(s, i, j) for i, j in ((0, 0), (1, 1), (2, 2), (0, 2), (2, 0))} for s in (a, b)]; K = np.kron(A[2, 2], B[0, 0])+np.kron(A[0, 0], B[2, 2])+nu*(np.kron(A[2, 0], B[0, 2])+np.kron(A[0, 2], B[2, 0]))+2*(1-nu)*np.kron(A[1, 1], B[1, 1])
    if parity < 2: n = len(a); V = np.array([np.outer(np.eye(n)[i], np.eye(n)[j]).ravel()+sign*np.outer(np.eye(n)[j], np.eye(n)[i]).ravel() for i in range(n) for j in range(i, n) if i != j or sign > 0]); V /= np.linalg.norm(V, axis=1)[:, None]; K = V@K@V.T
    s = eigh(K, eigvals_only=True); return np.sqrt(s[s > 1.])
if __name__ == "__main__":
    out = {}
    for src, nu in (("exact", .3), ("ritz", .225)):
        out[src] = {k: [float(f"{v:.9g}") for v in tones(nu, p, s) if v < 720] for k, p, s in (("s+", 0, 1), ("s-", 0, -1), ("a+", 1, 1), ("a-", 1, -1), ("pair", 2, 0))}; [print(src, k, np.round(v[:9], 4)) for k, v in out[src].items()]
    print("lowest tone, degree 20 and 30:", tones(.225, 1, 1, 20)[0], tones(.225, 1, 1, 30)[0]); json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "tones.json", "w"), indent=0)
