"""Rubber (Mooney-Rivlin, incompressible): exact solutions of Rivlin, and the meshes. python rubber.py N PREFIX      writes PREFIX_shell.msh and PREFIX_cyl.msh (hexahedra with NODES=8, 20 or 27 nodes, default 20)
Shell: radii 1 and 2, one eighth, blown up until the inner radius is 3. Cylinder: radius 1, length 1, ends turned by 2 rad and kept at their distance."""
import os, sys
import numpy as np
C1, C2, K = .4, .1, 5e3                                     # W = C1 (I1-3) + C2 (I2-3) + K/2 (J-1)^2; K is 5000 times the shear modulus 2 (C1+C2), nearly incompressible
A, B, LMAX, TWIST, NS = 1., 2., 3., 2., 10                    # radii of the shell, largest inner stretch, twist, number of load steps
def shell_pressure(la):                                      # pressure inside for an inner stretch la; the outer stretch follows from the constant volume
    from scipy.integrate import quad
    lb = (1+(la**3-1)*(A/B)**3)**(1/3); dW = lambda l: 4*C1*(l-l**-5)+4*C2*(l**3-l**-3); return quad(lambda l: dW(l)/(l**3-1), lb, la, epsabs=1e-12)[0]
def outer_stretch(la): return (1+(la**3-1)*(A/B)**3)**(1/3)
def torque(t): return np.pi*(C1+C2)*t                        # radius 1
def end_force(t): return -np.pi/2*(C1+2*C2)*t*t              # negative: the ends have to be pressed, or the cylinder gets longer (Poynting effect)
STEPS_SHELL, STEPS_CYL = np.linspace(1, LMAX, NS+1)[1:], np.linspace(0, TWIST, NS+1)[1:]


def write(name, blocks, n, groups):                          # blocks: maps from the unit cube to space; n: cells per direction; groups: name -> (number, test on the points of a face)
    nn = int(os.environ.get("NODES", 20)); o = 2 if nn > 8 else 1; Ff = [(0, 1, 2, 3), (0, 1, 4, 5), (0, 3, 4, 7), (1, 2, 5, 6), (2, 3, 6, 7), (4, 5, 6, 7)] if nn == 27 else []; P, key, cells = [], {}, []
    def node(x): k = tuple(np.round(x, 7)+0.); return key.setdefault(k, len(key)) if k in key or not P.append(x) else 0
    V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]; Ed = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)]; Fc = [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
    for f in blocks:
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    c = [np.array([i+a, j+b, k+c_]) for a, b, c_ in V]; q = c+[(c[a]+c[b])/2 for a, b in Ed] if o == 2 else c; q = q+[sum(c[a] for a in w)/4 for w in Ff]+([sum(c)/8] if nn == 27 else []); X = [f(*(p/np.array(n))) for p in q]; J = np.linalg.det(np.array([X[1]-X[0], X[3]-X[0], X[4]-X[0]])); assert J > 0, (name, J); cells.append([node(x) for x in X])
    P_ = np.array(P); faces = {}
    for c in cells:
        for fc in Fc: v = [c[a] for a in fc]; m = [c[8+(Ed.index((fc[a], fc[(a+1) % 4])) if (fc[a], fc[(a+1) % 4]) in Ed else Ed.index((fc[(a+1) % 4], fc[a])))] for a in range(4)] if o == 2 else []; m += [c[20+[tuple(sorted(w)) for w in Ff].index(tuple(sorted(fc)))]] if nn == 27 else []; s = tuple(sorted(v)); faces[s] = None if s in faces else v+m
    L = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(groups)+1), '3 1 "BODY"']+[f'2 {k} "{g}"' for g, (k, _) in groups.items()]+["$EndPhysicalNames", "$Nodes", str(len(P))]+["%d %.12g %.12g %.12g" % (i+1, *p) for i, p in enumerate(P)]+["$EndNodes", "$Elements"]; E = []
    for v in faces.values():
        if v:
            for g, (k, t) in groups.items():
                if all(t(P_[a]) for a in v): E.append(({8: 3, 20: 16, 27: 10}[nn], k, v))
    E += [({8: 5, 20: 17, 27: 12}[nn], 1, c) for c in cells]; L += [str(len(E))]+[" ".join(map(str, [i+1, t, 2, k, k]+[a+1 for a in v])) for i, (t, k, v) in enumerate(E)]+["$EndElements"]; open(name+".msh", "w").write("\n".join(L)+"\n"); print(name, len(P), "nodes", len(cells), "cells", {g: sum(e[1] == k for e in E) for g, (k, _) in groups.items()})
def meshes(n, pre):
    unit = lambda v: v/np.linalg.norm(v); r = lambda t: A+(B-A)*t; Z = np.eye(3)
    def patch(m):                                            # one third of the octant: from an axis to the middle of the sphere
        a, b, c = Z[m], Z[(m+1) % 3], Z[(m+2) % 3]
        def f(s, t, q): e0, e1, e2, e3 = a, unit(a+b), unit(a+b+c), unit(a+c); p = (1-s)*(1-t)*e0+s*(1-t)*e1+s*t*e2+(1-s)*t*e3; return unit(p)*r(q)
        return f
    z = lambda k: (lambda p: abs(p[k]) < 1e-7); write(pre+"_shell", [patch(m) for m in range(3)], (n, n, n), dict(INNER=(11, lambda p: np.linalg.norm(p) < A+1e-6), OUTER=(12, lambda p: np.linalg.norm(p) > B-1e-6), X0=(13, z(0)), Y0=(14, z(1)), Z0=(15, z(2))))
    h = .45; sq = lambda x, y, q: np.array([h*(2*x-1), h*(2*y-1), q])
    def side(k):                                             # ring between the inner square and the circle
        R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        def f(s, t, q): w = 2*t-1; i = np.array([h, h*w]); c = np.array([np.cos(np.pi/4*w), np.sin(np.pi/4*w)]); return np.r_[R(k*np.pi/2)@((1-s)*i+s*c), q]
        return f
    write(pre+"_cyl", [sq]+[side(k) for k in range(4)], (n, n, n), dict(BOT=(21, z(2)), TOP=(22, lambda p: abs(p[2]-1) < 1e-7), SIDE=(23, lambda p: abs(np.hypot(p[0], p[1])-1) < 1e-6)))
if __name__ == "__main__": meshes(int(sys.argv[1]), sys.argv[2])
