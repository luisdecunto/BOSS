"""Tiny bridges of silicon and gold hang over an electrode. With voltage the field pulls them down; above a certain voltage they snap onto the electrode. Shared by the tools: measured bridges, beam theory, Newton steps, comparison.
Units: micrometre, micronewton, megapascal, volt."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
EPS = 8.8541878e-6; NX, NG = (int(v) for v in os.environ.get("CELLS", "60 4").split())          # cells along half the bridge, and across the gap; field constant in microN/V2
CASES = {"610": dict(L=610., h=2.12, d=2.07, E=164e3, pre=-3.5, pad=(0, 1), V=8.76), "710": dict(L=710., h=2.12, d=2.07, E=164e3, pre=-3.5, pad=(0, 1), V=5.54), "gold": dict(L=225., h=1.7, d=1.7, E=80e3, pre=578/(20*1.7), pad=(.385, .615), V=64.5)}          # length, thickness, gap, stiffness, stress at the start, extent of the electrode, measured voltage. Silicon: Gupta 1996; gold: Ben Sassi 2018
NU = {"610": .22, "710": .22, "gold": .42}
def beam(c, m=400):
    """thin beam with stretching, field as between parallel plates; finite differences on half the bridge; the deflection in the middle is given, the voltage follows"""
    n = m; x = np.linspace(0, c["L"]/2, n+1); s = x[1]; EI, EA = c["E"]*c["h"]**3/12, c["E"]*c["h"]; on = np.clip((x-c["pad"][0]*c["L"])/s+.5, 0, 1) if c["pad"][0] else np.ones(n+1); I = sp.identity(n+1, format="csr"); e = np.ones(n+1); D2 = sp.diags([e[1:], -2*e, e[1:]], [-1, 0, 1]).tolil()/s**2; D2 = D2.tolil(); D2[0, 1] = 2/s**2; D2[n, n-1] = 2/s**2; D2 = D2.tocsr(); D4 = D2@D2; out = [(0., 0.)]; w = np.zeros(n+1); q = 0.          # clamped: the slope is zero at both ends, so mirror images
    for a in np.r_[.002, .008, .02, np.linspace(.04, .8, 39)]*c["d"]:
        for _ in range(60):
            dw = np.gradient(w, s); T = c["pre"]*c["h"]+EA*np.trapezoid(dw*dw, x)/(c["L"]); g = c["d"]-w; R = EI*(D4@w)-T*(D2@w)-q*on/(2*g*g); K = (EI*D4-T*D2-sp.diags(q*on/g**3)).tolil(); b = EA/c["L"]*2*(-(D2@w))*s; b[0] = b[-1] = 0; K[0] = 0; K[0, 0] = 1; R[0] = w[0]; f = -on/(2*g*g); f[0] = 0
            lu = sl.splu(K.tocsc()); u, v, z = lu.solve(-R), lu.solve(-f), lu.solve(np.r_[0, (D2@w)[1:]]); P = np.linalg.solve(np.array([[1-b@z, -b@v], [z[-1], v[-1]]]), np.array([b@u, a-w[-1]-u[-1]])); dT, dq = P; du = u+z*dT+v*dq; w = w+du; q += dq
            if np.abs(du).max() < 1e-11: break
        out.append((a, q))
    return np.array(out)
def top(A):
    """largest voltage on the curve deflection - voltage squared, and where"""
    A = np.asarray(A); i = int(np.argmax(A[:, 1])); j = slice(max(i-3, 0), i+4); p = np.poly1d(np.polyfit(A[j, 0]-A[i, 0], A[j, 1], 4)); r = [q.real for q in p.deriv().roots if abs(q.imag) < 1e-9 and abs(q.real) < A[i, 0]]; r = max(r, key=p); return float(p(r)), float(r+A[i, 0])
def theory(c): q, a = top(beam(c)); return float((q/EPS)**.5), a/c["d"]
def grid(c):
    """lines of the mesh: half the bridge, with a line at the end of the electrode; gap, then bridge (0 is its lower side)"""
    X = c["L"]/2; e = c["pad"][0]*c["L"]; k = round(NX*e/X) if e else 0; x = np.r_[np.linspace(0, e, k+1)[:-1], np.linspace(e, X, NX-k+1)] if e else np.linspace(0, X, NX+1); return x, np.r_[np.linspace(-c["d"], 0, NG+1)[:-1], np.linspace(0, c["h"], 3)]
def pull(c, n, part, fixed, middle, y0, assemble):
    """Pull the middle of the bridge down step by step; the voltage that holds it there follows (q = EPS V2). part: 0 bridge, 1 potential, 2 mesh in the gap, for each unknown. assemble(y) gives vector and matrix of the bridge, of the field, and of the mesh in the gap."""
    y, q, out, keep = y0.copy(), 0., [(0., 0., y0.copy())], np.setdiff1d(np.arange(n), fixed); S, F, A = (sp.diags((part == i).astype(float)) for i in range(3)); hold = np.zeros(n); hold[middle] = 1; hold = hold[keep]
    for a in np.r_[.002, .008, .02, np.linspace(.04, .72, 35)]*c["d"]:
        for it in range(40):
            rs, re, ra, Ks, Ke, Ka = assemble(y); r = S@(rs-q*re)+F@re+A@ra; K = S@(Ks-q*Ke)+F@Ke+A@Ka; lu = sl.splu(K[keep][:, keep].tocsc()); u, v = lu.solve(-r[keep]), lu.solve((S@re)[keep]); dq = (-a-y[middle]-hold@u)/(hold@v); d = u+dq*v; y[keep] += d; q += dq
            if np.abs(d).max() < 1e-9: break
        out.append((a, q, y.copy()))
    return out
def judge(runs, unknowns, wall):
    """runs: {bridge: [(deflection, q, state)]}"""
    d = dict(unknowns=unknowns, wall=wall)
    for k, H in runs.items(): c = CASES[k]; q, a = top([(h[0], h[1]) for h in H]); V, at = theory(c); B_ = beam(c); d[k] = dict(volt=float((q/EPS)**.5), sink=a/c["d"], volt_theory=V, sink_theory=at, measured=c["V"], curve=[[h[0]/c["d"], float((max(h[1], 0)/EPS)**.5)] for h in H], theory=[[b[0]/c["d"], float((b[1]/EPS)**.5)] for b in B_])
    json.dump(d, open("bridge.json", "w")); print("RESULT", {k: {a: round(b, 4) for a, b in d[k].items() if not isinstance(b, list)} for k in runs}, unknowns, "unknowns", round(wall), "s", flush=True)
if __name__ == "__main__":
    for k, c in CASES.items(): print(k, theory(c), "measured", c["V"])
