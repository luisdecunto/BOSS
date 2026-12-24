"""Two glued strips of PVDF, poled in opposite directions, electrodes on the outer faces. A voltage bends the strip (actuator); bending makes a voltage (sensor).
In each half: s = EY e - p e31 E, D = p e31 e + eps E  (e, s: strain and stress along the strip, E: field through the thickness, p = +1 below, -1 above; free sideways).
Beam solution with the full coupling: cross-sections stay flat, D constant through the thickness of each half. Curvature k:  a k = moment + g V,  a = EY H^3/12 (1 + small part), g = e31 h^2/H."""
import json
import numpy as np
L, H = .1, .001                                          # length and total thickness (m), the strip of Tzou and Tseng (1990)
EY, NU, E31, EPS = 2e9, .29, .046, 1.062e-10             # Pa, -, C/m2, F/m
LIFT, NE, GAP = .01, 5, .001                             # sensor: the tip is lifted by 1 cm; NE electrodes one after the other, 1 mm between them
h = H/2; A = EY*H**3/12+E31**2/EPS*(2*h**3/3-h**4/H); G = E31*h**2/H; C1 = E31*h**2/EPS
def bend(): return G/A*L**2/2, G/(EY*H**3/12)*L**2/2     # tip for 1 volt: full coupling; field simply taken as V/H
def spans(n): return [(i*L/n+(GAP/2 if i else 0), (i+1)*L/n-(GAP/2 if i < n-1 else 0)) for i in range(n)]
def volts(n):
    """n electrodes: a k = F (L-x) - g V_i above electrode i, V_i = C1 (mean k), tip = LIFT"""
    e = np.array(spans(n)); w = e[:, 1]-e[:, 0]; xm = e.mean(1); M = np.zeros((n+1, n+1)); r = np.zeros(n+1); r[n] = LIFT
    for i in range(n): M[i, i] = 1+C1*G/A; M[i, n] = -C1*(L-xm[i])/A; M[n, i] = -G*(L-xm[i])*w[i]/A
    M[n, n] = L**3/3/A; return np.linalg.solve(M, r)[:n]
def store(tip, v1, v5, unknowns, wall):
    e, s = bend(); d = dict(tip=float(tip), tip_exact=e, tip_simple=s, volt=float(v1), volt_exact=float(volts(1)[0]), volts=list(map(float, v5)), volts_exact=list(map(float, volts(NE))), unknowns=int(unknowns), wall=wall)
    d["volts_error"] = float(np.abs(np.array(d["volts"])-d["volts_exact"]).max()/max(d["volts_exact"])); json.dump(d, open("piezo.json", "w"), indent=1); print("RESULT", d)
def floating(Q0, C):
    """voltages of electrodes without charge: Q0 = charges with 0 volts everywhere, C = charges for 1 volt on each"""
    return np.linalg.solve(C, -Q0)
if __name__ == "__main__": print(bend(), volts(1), volts(NE), "coupling", E31**2/EPS/EY)
