"""Sound that leaves an open pipe (Levine and Schwinger 1948). Shared by the tools: exact answer, mesh, equations, evaluation. Radius of the pipe 1, speed of sound 1, wave number k (so k is also ka).
A plane wave exp(i k x) runs in the pipe to its open end at x = 0. A part comes back, R = -|R| exp(2 i k l); l is the length by which the pipe seems to be longer. The pipe is endless to the left, its wall is rigid and has no thickness. Around the open air lies a layer that swallows the sound (perfectly matched layer)."""
import json, os, time
import numpy as np, scipy.sparse.linalg as sl
from scipy.integrate import quad
from scipy.special import ive, j1, kve, y1
CELL = float(os.environ.get("CELL", 1.)); KS = (.01, .1, .25, .5, .75, 1., 1.5, 2., 2.5, 3., 3.5); LONG, AIR, LAYER = 4., 6., 5.          # length of the pipe that is calculated, width of the open air around the end, thickness of the layer
def exact(k):
    """|R| and l, from the formulas of the paper (x = k sin t takes the root out of the integral)"""
    q = lambda f, a, b: quad(f, a, b, limit=400)[0]; a = q(lambda t: np.arctan2(j1(k*np.sin(t)), -y1(k*np.sin(t)))/np.sin(t), 0, np.pi/2)/k; b = q(lambda t: np.log(np.pi*j1(k*np.sin(t))*np.hypot(j1(k*np.sin(t)), y1(k*np.sin(t))))/np.sin(t), 0, np.pi/2)/k; c = q(lambda s: -np.log(2*ive(1, np.exp(s))*kve(1, np.exp(s)))/np.hypot(np.exp(s), k), -12, 6.9)+(6.9+1)*np.exp(-6.9)
    return float(np.exp(-2*k/np.pi*a)), float((b+c)/np.pi)
def mesh(name):
    """half section, x along the pipe, y the distance from its axis. The wall is a slit: the pipe and the air outside have their own points there, except at the edge"""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo; E = AIR+LAYER; P = [o.addPoint(*q, 0) for q in ((-LONG, 0), (0, 0), (0, 1), (-LONG, 1), (E, 0), (E, E), (-E, E), (-E, 1))]; L = lambda a, b: o.addLine(P[a], P[b]); mouth, back = L(1, 2), L(3, 0); s1 = o.addPlaneSurface([o.addCurveLoop([L(0, 1), mouth, L(2, 3), back])]); s2 = o.addPlaneSurface([o.addCurveLoop([L(1, 4), L(4, 5), L(5, 6), L(6, 7), L(7, 2), -mouth])]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [s1, s2], 1, "AIR"); gmsh.model.addPhysicalGroup(1, [back], 2, "BACK"); f = gmsh.model.mesh.field; f.add("MathEval", 1); f.setString(1, "F", f"{CELL:g}*Min(.0001+.25*Sqrt(x*x+(y-1)*(y-1)),.3)"); f.setAsBackgroundMesh(1)
    [gmsh.option.setNumber("Mesh.MeshSize"+k, 0) for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature")]; gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh
def layer(k, x, y):
    """factors of p_x q_x, p_y q_y and p q (times the distance from the axis), complex in the layer; none inside the pipe"""
    a = lambda s: 1+1j*(40/k)*np.clip(s-AIR, 0, None)**2/LAYER**3; A = lambda s: s+1j*(40/k)*np.clip(s-AIR, 0, None)**3/3/LAYER**3; sx, sy, r = a(np.where((x < 0) & (y < 1), 0, np.abs(x))), a(y), A(y); return sy/sx*r, sx/sy*r, -k*k*sx*sy*r
def judge(matrix, back, unknowns, shot=None):
    """matrix(f): f(x, y) gives three factors; sparse matrix of f1 p_x q_x + f2 p_y q_y + f3 p q. back: (matrix, vector) of p q y and q y along the cut through the pipe. shot(k, p): keep a field for the video"""
    t0 = time.time(); rows = []
    for k in KS:
        z = np.exp(-1j*k*LONG); F = lambda x, y: layer(k, x, y); A = (matrix(lambda x, y: [np.real(q) for q in F(x, y)])+1j*matrix(lambda x, y: [np.imag(q) for q in F(x, y)])-1j*k*back[0]).tocsc(); p = sl.spsolve(A, -2j*k*z*back[1]); R = (2*back[1]@p-z)*z; e = exact(k); q = dict(k=k, R=float(abs(R)), l=float(np.angle(-R)/2/k), R_exact=e[0], l_exact=e[1]); rows.append(q); shot and shot(k, p); print("RESULT", {a: round(b, 5) for a, b in q.items()}, "%.0f s" % (time.time()-t0), flush=True)
    D = lambda n: float(max(abs(q[n]/q[n+"_exact"]-1) for q in rows)); json.dump(dict(rows=rows, worst_R=D("R"), worst_l=D("l"), unknowns=2*unknowns, wall=time.time()-t0), open("pipe.json", "w")); print("RESULT worst", D("R"), D("l"))
if __name__ == "__main__": print([(k, *np.round(exact(k), 5)) for k in (1e-3, .1, .5, 1., 2., 3., 3.5)])
