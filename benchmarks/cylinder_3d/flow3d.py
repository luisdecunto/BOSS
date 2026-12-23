"""Laminar flow around a cylinder in a square channel, 3D, Re = 20 (DFG benchmark 3D-1Z, Schaefer and Turek 1996). Shared by the tools: sizes, the grid as a set of blocks, judging. The flow is symmetric to the middle plane, so half of the channel is enough."""
import json
import numpy as np
H, LONG, XC, YC, RAD, NU, UM = .41, 2.5, .5, .2, .05, 1e-3, .45; MEAN = 4/9*UM; SCALE = 2/(MEAN**2*2*RAD*H)          # coefficient = SCALE x force on the whole cylinder
CD, CL = 6.18533, .009401                                    # Braack and Richter 2006, quoted by Bayraktar, Mierka and Turek 2012
inflow = lambda y, z: 16*UM*y*z*(H-y)*(H-z)/H**4
def blocks(n):                                               # grid in the plane: four blocks around the cylinder (a square), one before and one behind; n cells on a quarter of the circle. Each block: function of (s, t) in the unit square, cells along s and t, grading of s
    a, b = XC-YC, XC+H-YC; C = [(a, 0), (b, 0), (b, H), (a, H)]; q = []
    for k in range(4):
        p, r = np.array(C[k]), np.array(C[(k+1) % 4]); w = -3*np.pi/4+k*np.pi/2
        def f(s, t, p=p, r=r, w=w): e = np.array([XC, YC])+RAD*np.array([np.cos(w+t*np.pi/2), np.sin(w+t*np.pi/2)]); return e*(1-s)+(p+(r-p)*t)*s
        q.append((f, round(1.25*n), n, 6.))
    q.append((lambda s, t: np.array([a*(1-s), H*t]), max(2, round(.6*n)), n, 3.)); q.append((lambda s, t: np.array([b+(LONG-b)*s, H*t]), round(2.*n), n, 4.)); return q
def grade(m, g): x = np.linspace(0, 1, m+1); return x if g == 1 or m == 1 else (g**x-1)/(g-1)          # last cell / first cell is about g
def judge(n, cd, cl, wall, unknowns, **more): r = dict(cd=float(cd), cl=float(cl), cd_error=float(cd/CD-1), cl_error=float(cl/CL-1), wall=wall, unknowns=int(unknowns), **more); json.dump(r, open(f"flow3d_{n}.json", "w")); print("RESULT", n, r)
