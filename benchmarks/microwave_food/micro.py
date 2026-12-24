"""A long cylinder of moist food in a plane microwave (2.45 GHz, electric field along the axis). Exact: Bessel series for the field, then the steady temperature with cooling at the surface.
Time factor exp(+i w t), permittivity er = e1 - i e2. Heating q = w e0 e2 |E|^2/2. Lengths in m, field of the incoming wave E0 (V/m)."""
import json
import numpy as np
from scipy.special import hankel2, h2vp, jv, jvp
from scipy.integrate import cumulative_trapezoid
F0, ER, E0 = 2.45e9, 50-15j, 2000.                       # Hz, relative permittivity (our choice, typical for moist food), V/m
KT, HT = .5, 20.                                         # heat conduction W/(m K) and cooling at the surface W/(m2 K)
C0, EPS0 = 299792458., 8.8541878128e-12; W = 2*np.pi*F0; K0 = W/C0; K1 = K0*np.sqrt(ER)
RADII = {"thin": .008, "middle": .020, "thick": .045}; NM = 40
def outer(a): return a+.10                                # the calculated region ends here
def heating(E): return W*EPS0*(-ER.imag)*np.abs(E)**2/2
def modes(a):
    n = np.arange(NM); s = (-1j)**n*np.where(n == 0, 1, 2); J, dJ, H, dH, Ji, dJi = jv(n, K0*a), K0*jvp(n, K0*a), hankel2(n, K0*a), K0*h2vp(n, K0*a), jv(n, K1*a), K1*jvp(n, K1*a)
    D = Ji*dH-dJi*H; return s*(J*dH-dJ*H)/D, s*(J*dJi-dJ*Ji)/D            # inside, scattered
def field(a, x, y):
    r, t = np.hypot(x, y), np.arctan2(y, x); c, b = modes(a); E = np.zeros(r.shape, complex); i = r <= a*(1+1e-9)
    for n in range(NM): E[i] += c[n]*jv(n, K1*r[i])*np.cos(n*t[i]); E[~i] += ((-1j)**n*(1 if n == 0 else 2)*jv(n, K0*r[~i])+b[n]*hankel2(n, K0*r[~i]))*np.cos(n*t[~i])
    return E0*E
def warm(a, nr=1601, nt=128):
    """rise of the temperature on a polar grid: heating split into cos(n t), each part solved with the integrals of r^n and r^-n"""
    r = np.linspace(0, a, nr); t = np.arange(nt)*2*np.pi/nt; R, T = np.meshgrid(r, t, indexing="ij"); q = heating(field(a, R*np.cos(T), R*np.sin(T))); Q = np.fft.rfft(q, axis=1).real/nt; Q[:, 1:] *= 2; U = np.zeros(q.shape); s = r/a; power = np.trapezoid(Q[:, 0]*2*np.pi*r, r)
    for n in range(40):
        if n == 0: g = cumulative_trapezoid(Q[:, 0]*r, r, initial=0); d = np.divide(g, r, out=np.zeros(nr), where=r > 0)/KT; u = g[-1]/a/HT+(lambda c: c[-1]-c)(cumulative_trapezoid(d, r, initial=0))
        else:
            I = cumulative_trapezoid(s**(n+1)*Q[:, n], s, initial=0)*a*a/KT; o = np.divide(Q[:, n], s**(n-1), out=np.zeros(nr), where=s > 1e-3*n); O = cumulative_trapezoid(o, s, initial=0)*a*a/KT; O = O[-1]-O
            v = (np.divide(I, s**n, out=np.zeros(nr), where=s > 1e-3*n)+s**n*O)/2/n; bi = HT*a/KT; u = v+s**n*I[-1]*(n-bi)/(n+bi)/2/n
        U += u[:, None]*np.cos(n*t)
    return r, t, U, power
def judge(name, x, y, E, T, power, unknowns, wall):
    """x, y, E, T at points inside the food"""
    a = RADII[name]; Ee = field(a, x, y); q, qe = heating(E), heating(Ee); r, t, U, P = warm(a); from scipy.interpolate import RegularGridInterpolator as I
    Te = I((r, np.r_[t, 2*np.pi]), np.c_[U, U[:, :1]])(np.c_[np.minimum(np.hypot(x, y), a), np.arctan2(y, x)%(2*np.pi)]); m = lambda s: int(np.argmax(s)); fl = float; mid = m(-np.hypot(x, y))
    return dict(radius=a, power=fl(power), power_exact=fl(P), peak=fl(q.max()), peak_exact=fl(qe.max()), peak_at=[fl(x[m(q)]/a), fl(y[m(q)]/a)], heat_error=fl(np.abs(q-qe).max()/qe.max()), middle_over_mean=fl(q[mid]*np.pi*a*a/power), warmest=fl(T.max()), warmest_exact=fl(Te.max()), warmest_at=fl(x[m(T)]/a), warm_error=fl(np.abs(T-Te).max()/Te.max()), unknowns=int(unknowns), wall=wall)
def absorb(R):
    """outer edge that lets waves leave (Bayliss and Turkel, second order): dE/dr = al E + be d2E/ds2 for the scattered part"""
    z = 1/R+1j*K0; return -1j*K0-1/(2*R)+1/(8*R*R*z), 1/(2*z)
def store(d): json.dump(d, open("micro.json", "w"), indent=1); [print("RESULT", k, {a: (float(f"{b:.5g}") if isinstance(b, float) else b) for a, b in v.items()}) for k, v in d.items()]
if __name__ == "__main__":
    for k, a in RADII.items(): r, t, U, P = warm(a); th = np.linspace(0, np.pi, 7); e = 1e-6; f = lambda s: field(a, a*(1+s)*np.cos(th), a*(1+s)*np.sin(th)); print(k, "power W/m", P, "check by surface", 2*np.pi*a*HT*U[-1].mean(), "warmest", U.max(), "jump at the surface", np.abs(f(1e-8)-f(-1e-8)).max()/E0)
