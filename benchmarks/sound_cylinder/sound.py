"""A plane sound wave hits a hard cylinder of radius 1. Pressure = incoming exp(ikx) + scattered; exact series of Bessel and Hankel functions.
The outside is infinite: from radius 3 to 4 a layer swallows the waves (PML), where the radius becomes complex."""
import json, sys
import gmsh, numpy as np
from scipy.special import h1vp, hankel1, jvp
RIN, ROUT = 3., 4.
def series(k, r, th):
    s = np.zeros(np.shape(r), complex)
    for n in range(int(k)+40): c = (1 if n == 0 else 2)*1j**n*jvp(n, k)/h1vp(n, k); t = c*hankel1(n, k*np.asarray(r))*np.cos(n*np.asarray(th)); s -= t
    return s
def mesh(h, name="sound.msh"):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.geo; o = g.addPoint(0, 0, 0); L = []; P = []
    for r in (1., RIN, ROUT): p = [g.addPoint(r*np.cos(a), r*np.sin(a), 0) for a in (0, np.pi/2, np.pi)]; P.append(p); L.append([g.addCircleArc(p[0], o, p[1]), g.addCircleArc(p[1], o, p[2])])
    for i, t in ((0, 1), (1, 2)): a, b = g.addLine(P[i][0], P[i+1][0]), g.addLine(P[i][2], P[i+1][2]); g.addPlaneSurface([g.addCurveLoop([a, *L[i+1], -b, -L[i][1], -L[i][0]])], t); gmsh.model.geo.synchronize(); gmsh.model.addPhysicalGroup(2, [t], t)
    gmsh.model.addPhysicalGroup(1, L[0], 11); gmsh.model.addPhysicalGroup(1, L[2], 12); [gmsh.option.setNumber("Mesh."+q, h) for q in ("MeshSizeMax", "MeshSizeMin")]; gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.write(name); return gmsh
def judge(k, x, y, u):                                      # x, y, scattered pressure at the nodes, without the layer
    r, th = np.hypot(x, y), np.arctan2(y, x); w = (r < RIN-1e-6) & (r > 1-1e-3); ex = series(k, np.maximum(r[w], 1), th[w]); e = np.abs(u[w]-ex).max()/np.abs(ex).max(); b = np.abs(r-1) < 1e-3; tot = np.abs(np.exp(1j*k*x[b])+u[b]); i = np.argmax(tot); f = series(k, np.ones(721), np.linspace(0, np.pi, 721)); exact_max = np.abs(np.exp(1j*k*np.cos(np.linspace(0, np.pi, 721)))+f).max(); s = np.abs(np.exp(1j*k)+series(k, np.array([1.]), np.array([0.]))[0]); j = np.argmin(np.hypot(x-1, y)); return dict(k=k, largest_error=float(e), loudest=float(tot[i]), loudest_exact=float(exact_max), behind=float(abs(np.exp(1j*k*x[j])+u[j])), behind_exact=float(s))
