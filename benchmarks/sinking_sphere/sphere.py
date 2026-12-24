"""A sphere of 15 mm sinks in a box of silicone oil, as in the experiment of ten Cate and others (2002). Shared by the tools: data, mesh, steps in time, comparison. Units: mm, s, g (so forces are in uN, viscosity in g/mm/s = Pa s).
The box was 100 x 100 x 160 mm. We calculate a round one. The walls slow a small sphere by 1.9040 d/a in a square box of width a, and by 2.1044 d/D in a round one (Happel and Brenner, slow flow), so D = 110.5 mm does the same."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
D, RS, H, START, WIDE = 15., 7.5, 160., 127.5, 100*2.1044/1.9040/2; G = 9810.; RHO_S = 1120e-6; VOL = 4/3*np.pi*RS**3; EDGE = 9.5          # g/mm3; EDGE: part of the mesh that moves with the sphere, above and below its middle
CASES = {"E1": dict(rho=970e-6, mu=.373, u=38., share=.947, T=4.4, Re=1.5), "E2": dict(rho=965e-6, mu=.212, u=60., share=.953, T=2.8, Re=4.1), "E3": dict(rho=962e-6, mu=.113, u=91., share=.959, T=1.9, Re=11.6), "E4": dict(rho=960e-6, mu=.058, u=128., share=.955, T=1.45, Re=31.9)}          # table of the experiment; u: speed without walls, share: fastest measured speed / u
STEPS = int(os.environ.get("STEPS", 200)); CELL = float(os.environ.get("CELL", .7)); STOP = 5.
def mesh():
    """triangles on the half plane r > 0; the lines START +- EDGE are edges of cells"""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.occ; z = [0, START-EDGE, START+EDGE, H]; R = [g.addRectangle(0, a, 0, WIDE, b-a) for a, b in zip(z, z[1:])]; d = g.addDisk(0, START, 0, RS, RS); g.cut([(2, R[1])], [(2, d)]); g.fragment([(2, R[0])], [(2, R[1]), (2, R[2])]); g.synchronize(); f = gmsh.model.mesh.field; f.add("MathEval", 1); f.setString(1, "F", f"{CELL}*(0.45+0.17*max(sqrt(x*x+(y-{START})*(y-{START}))-{RS},0))"); f.add("MathEval", 2); f.setString(2, "F", f"{CELL}*4.5"); f.add("Min", 3); f.setNumbers(3, "FieldsList", [1, 2]); f.setAsBackgroundMesh(3); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]; gmsh.model.mesh.generate(2); tag, x, _ = gmsh.model.mesh.getNodes(); x = np.array(x).reshape(-1, 3)[:, :2]; new = np.zeros(int(max(tag))+1, int); new[np.array(tag, int)] = np.arange(len(tag)); t = new[np.array(gmsh.model.mesh.getElementsByType(2)[1], int)].reshape(-1, 3); gmsh.finalize(); used = np.unique(t); k = np.zeros(len(x), int); k[used] = np.arange(len(used)); x, t = x[used], k[t]; a = x[t]; c = (a[:, 1, 0]-a[:, 0, 0])*(a[:, 2, 1]-a[:, 0, 1])-(a[:, 1, 1]-a[:, 0, 1])*(a[:, 2, 0]-a[:, 0, 0]); t[c < 0] = t[c < 0][:, ::-1]; np.savez("mesh.npz", x=x, t=t); print("points", len(x), "cells", len(t))
def move(z, s):
    """where a point of the first mesh is when the sphere has sunk by s, and its share of the sphere's speed"""
    lo, hi = START-EDGE, START+EDGE; f = np.where(z < lo, z/lo, np.where(z > hi, (H-z)/(H-hi), 1.)); return z-s*f, f
def sink(name, n, x, tie, zero, first, matrix, save=None):
    """Steps in time (second order). x: places of the n unknowns; tie: those that are the upright speed on the sphere; zero: those that stay zero. matrix(s, W, old, older, dt, begin) gives the matrix and right side of the liquid."""
    c = CASES[name]; dt = c["T"]/STEPS; keep = np.setdiff1d(np.arange(n), np.r_[tie, zero]); m = len(keep); P = sp.csr_matrix((np.ones(m+len(tie)), (np.r_[keep, tie], np.r_[np.arange(m), np.full(len(tie), m)])), shape=(n, m+1)); ms, push = RHO_S*VOL, -(RHO_S-c["rho"])*VOL*G; old, older, s, W, W0, out = np.zeros(n), np.zeros(n), 0., 0., 0., [(0., 0., 0.)]
    for i in range(STEPS):
        b0, b1, b2 = (1, -1, 0) if i == 0 else (1.5, -2, .5); guess = W if i == 0 else 2*W-W0; ds = -dt*guess if i == 0 else -dt*(guess+W)/2; K, r = matrix(s+ds, -guess, old, older, dt, (b0, b1, b2)); A = (P.T@K@P).tolil(); f = P.T@r; A[m, m] += ms*b0/dt; f[m] += push-ms*(b1*W+b2*W0)/dt; y = sl.splu(A.tocsc()).solve(f); older, old = old, P@y; W0, W = W, float(y[m]); s += -dt*W if i == 0 else -dt*(W+W0)/2; out.append(((i+1)*dt, s, -W))
        if save and i % save[0] == 0: save[1](s, old)
        if START-RS-s < STOP: break
    return np.array(out)
def judge(runs, unknowns, wall):
    d = dict(unknowns=unknowns, wall=wall)
    for k, a in runs.items(): c = CASES[k]; d[k] = dict(top=float(a[:, 2].max()), measured=c["u"]*c["share"], t=a[:, 0].round(5).tolist(), gap=(START-RS-a[:, 1]).round(4).tolist(), speed=a[:, 2].round(4).tolist())
    json.dump(d, open("sphere.json", "w")); print("RESULT", {k: (round(d[k]["top"], 3), round(d[k]["measured"], 3), f"{100*(d[k]['top']/d[k]['measured']-1):+.1f} %") for k in runs}, unknowns, "unknowns", round(wall), "s", flush=True)
if __name__ == "__main__": mesh()
