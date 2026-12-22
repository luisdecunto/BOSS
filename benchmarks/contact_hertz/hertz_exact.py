"""Exact line contact of two equal bodies: Hertz (pressure) and Cattaneo-Mindlin (friction with a sticking middle). E = 1, nu = 0.3, radius 1, friction 0.3, per unit length."""
import numpy as np
E, NU, R, MU = 1., .3, 1., .3; ES = E/(2*(1-NU**2)); PRESS, DRAG, NP, ND = .0046, .0012, 8, 12          # how far the top is moved down and sideways, in how many steps
def half_width(P): return np.sqrt(4*P*R/(np.pi*ES))
def pressure(x, P): a = half_width(P); return 2*P/(np.pi*a)*np.sqrt(np.clip(1-(x/a)**2, 0, None))
def stick(P, Q): return half_width(P)*np.sqrt(max(0., 1-abs(Q)/(MU*P)))
def shear(x, P, Q): a, c = half_width(P), stick(P, Q); p0 = 2*P/(np.pi*a); return MU*p0*(np.sqrt(np.clip(1-(x/a)**2, 0, None))-(c/a*np.sqrt(np.clip(1-(x/c)**2, 0, None)) if c > 0 else 0))
def compare(steps):
    """steps: list of (P, Q, x, p, q) with the contact stresses along the surface. Errors at the end of pressing and at the step closest to Q = MU P / 2."""
    I = lambda f, x: float(((f[1:]+f[:-1])/2*np.diff(x)).sum()); k = NP-1; j = NP+int(np.argmin([abs(abs(s[1])/s[0]/MU-.5) for s in steps[NP:]])); out = {}
    for name, i in (("hertz", k), ("mindlin", j)):
        P, Q, x, p, q = steps[i]; o = np.argsort(x); x, p, q = x[o], p[o], q[o]; a = half_width(P); w = np.abs(x) < 1.6*a; x, p, q = x[w], p[w], q[w]; e = pressure(x, P); out.update({name+"_load": float(P), name+"_force_ratio": float(abs(Q)/P/MU), name+"_peak": float(p.max()), name+"_peak_exact": float(2*P/np.pi/a), name+"_pressure_error": I(np.abs(p-e), x)/I(e, x), name+"_load_check": I(p, x)/P-1, name+"_x": x.tolist(), name+"_p": p.tolist(), name+"_q": q.tolist()})
        r = p > .5*p.max(); m, b = np.polyfit(x[r]**2, p[r]**2, 1); out[name+"_width"] = float(np.sqrt(-b/m));          # p^2 is a straight line in x^2, zero at the edge
        out[name+"_width_exact"] = float(a)
    s = np.sign(I(q, x)) or 1.; e = shear(x, P, Q); out.update(friction_error=I(np.abs(s*q-e), x)/I(e, x), stick_exact=float(stick(P, Q)), friction_check=I(s*q, x)/abs(Q)-1); ratio = np.interp(0., x, np.abs(q))/np.interp(0., x, p)/MU; out["stick"] = float(out["mindlin_width"]*(1-ratio)); return out          # friction in the middle = MU p (1 - c/a)
