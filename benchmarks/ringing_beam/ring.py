"""A small silicon beam, clamped at both ends, rings. The side that is squeezed gets warm, the stretched one cool; heat flows across and takes energy out of the motion. The loss is largest when the heat needs about one swing to cross the beam.
Exact for slender beams: Lifshitz and Roukes (2000), loss 1/Q = E al^2 T0/C (6/x^2 - 6/x^3 (sinh x + sin x)/(cosh x + cos x)), x = b sqrt(w C/(2 k)). Plane stress; the change of frequency is of the same size as the loss."""
import json
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
EY, NU, RHO, AL, K, C, T0 = 1.6e11, .22, 2330., 2.6e-6, 148., 2330*700., 300.          # silicon, SI units
ASPECT = 50.                                              # length / thickness
def omega(b): return 4.730040744862704**2*b/(ASPECT*b)**2*np.sqrt(EY/(12*RHO))
def loss(b, w): x = b*np.sqrt(w*C/(2*K)); return EY*AL**2*T0/C*(6/x**2-6/x**3*(np.sinh(x)+np.sin(x))/(np.cosh(x)+np.cos(x)))
XS = (.8, 1.4, 2.225, 4., 8.)                            # x of the runs: heat crosses fast ... slowly
def thickness(x): return x**2*2*K/C/(omega(1.))          # x^2 = b^2 w C/(2k), w = omega(1)/b
def ring(M, S, G, L, H, free):
    """complex frequency of the first bending mode. (S - w^2 M) u - G T = 0, (K L + i w C H) T + i w T0 G' u = 0. Temperature eliminated, then inverse iteration"""
    M, S, G = M[free][:, free], S[free][:, free], G[free]; lu = sl.splu(S.tocsc()); u = np.random.default_rng(0).random(S.shape[0]); w2 = 0
    for i in range(60): u = lu.solve(M@u); u /= np.sqrt(u@(M@u)); old, w2 = w2, u@(S@u); w = np.sqrt(w2)
    dry = w; v = u.astype(complex)
    for i in range(8):                                    # K(w) u = w^2 M u
        T = sl.splu((K*L+1j*w*C*H).tocsc()).solve(-1j*w*T0*(G.T@v)); r = S@v-G@T; w = np.sqrt((v@r)/(v@(M@v))); r = w*w*(M@v)+G@T; v = lu.solve(r.real)+1j*lu.solve(r.imag); v /= np.sqrt(v@(M@v))
    return dry, w, v, T
def store(rows): out = [dict(x=x, thickness=float(b), frequency=float(d/2/np.pi), frequency_exact=float(omega(b)/2/np.pi), loss=float(2*w.imag/w.real), loss_exact=float(loss(b, w.real)), unknowns=int(n), wall=t) for x, b, d, w, n, t in rows]; json.dump(out, open("ring.json", "w"), indent=1); [print("RESULT", {k: float(f"{v:.5g}") for k, v in r.items()}, f"{r['loss']/r['loss_exact']-1:+.2%}") for r in out]
if __name__ == "__main__": [print(x, f"thickness {thickness(x)*1e6:.4g} um, {omega(thickness(x))/2/np.pi/1e6:.4g} MHz, loss {loss(thickness(x), omega(thickness(x))):.4g}") for x in XS]
