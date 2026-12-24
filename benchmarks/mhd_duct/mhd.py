"""Liquid metal in a square duct with a magnetic field across it (along y): exact solutions as series. Shercliff (1953): walls do not conduct. Hunt (1965): the two walls that
the field hits conduct perfectly, the side walls do not. Units: half width 1, velocity so that  lap u + Ha db/dy + 1 = 0,  lap b + Ha du/dy = 0  (b: field made by the flow).
Channel between two plates (Hartmann): u ~ cosh Ha - cosh(Ha y)."""
import json
import numpy as np
CASES = [("shercliff", 20.), ("shercliff", 500.), ("hunt", 20.), ("hunt", 500.)]
def modes(kind, Ha, n=400):
    l = (np.arange(n)+.5)*np.pi; c = 2*(-1.)**np.arange(n)/l; al = np.sqrt(l**2+Ha**2/4); r1, r2 = l**2/(Ha/2+al), -Ha/2-al; p = c/l**2; e1, e2 = np.exp(-2*r1), np.exp(2*r2)          # z = u+b = p + A exp(r1 (y-1)) + B exp(r2 (y+1))
    if kind == "shercliff": a, b, d, e, f, g = np.ones(n), e2, e1, np.ones(n), -p, -p                                 # z(1) = z(-1) = 0
    else: a, b, d, e, f, g = 1+e1, 1+e2, r1*(1+e1), r2*(1+e2), -2*p, 0*p                                              # u(1) = 0 and db/dy(1) = 0
    D = a*e-b*d; return l, p, r1, r2, (f*e-b*g)/D, (a*g-d*f)/D
def field(kind, Ha, x, y):
    """u and b at points x, y"""
    l, p, r1, r2, A, B = modes(kind, Ha); x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); u, b = np.zeros(x.shape), np.zeros(x.shape); z = lambda k, s: p[k]+A[k]*np.exp(r1[k]*(s-1))+B[k]*np.exp(r2[k]*(s+1))
    for k in range(len(l)): c = np.cos(l[k]*x); zp, zm = z(k, y), z(k, -y); u += c*(zp+zm)/2; b += c*(zp-zm)/2
    return u, b
def flow(kind, Ha):
    """flow through the whole cross-section (area 4)"""
    l, p, r1, r2, A, B = modes(kind, Ha, 4000); return float((2*(-1.)**np.arange(len(l))/l*(2*p+A*(1-np.exp(-2*r1))/r1-B*(1-np.exp(2*r2))/r2)).sum())
def spacing(n, Ha, layer):
    """0..1 with n cells, fine towards 1; layer: thickness of the thin layer there"""
    s = np.linspace(0, 1, n+1); k = max(np.log(1/layer)*.62, .5); return np.tanh(k*s)/np.tanh(k)
def grid(n, Ha): return spacing(n, Ha, min(1., 1/np.sqrt(Ha))), spacing(n, Ha, min(1., 1/Ha))          # x: side layers 1/sqrt(Ha), y: Hartmann layers 1/Ha
def judge(kind, Ha, Q, x, y, u, b, unknowns, wall):
    ue, be = field(kind, Ha, x, y); return dict(kind=kind, Ha=Ha, flow=float(Q), flow_exact=flow(kind, Ha), peak=float(u.max()), peak_exact=float(ue.max()), speed_error=float(np.abs(u-ue).max()/ue.max()), field_error=float(np.abs(b-be).max()/np.abs(be).max()), unknowns=int(unknowns), wall=wall)
def store(rows): json.dump({f"{r['kind']}_{r['Ha']:g}": r for r in rows}, open("mhd.json", "w"), indent=1); [print("RESULT", {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in r.items()}) for r in rows]
if __name__ == "__main__": [print(k, h, f"flow {flow(k, h):.6e}", "4/Ha", 4/h) for k, h in CASES]; print("equations", [float(np.abs(r).max()) for r in (lambda e, X, Y: [(lambda F: (F(X+e, Y)[i]+F(X-e, Y)[i]+F(X, Y+e)[i]+F(X, Y-e)[i]-4*F(X, Y)[i])/e**2+20*(F(X, Y+e)[1-i]-F(X, Y-e)[1-i])/2/e+(1-i))(lambda a, b, k=k: field(k, 20., a, b)) for k in ("shercliff", "hunt") for i in (0, 1)])(1e-3, *np.meshgrid(np.linspace(-.7, .7, 5), np.linspace(-.8, .8, 5)))])
