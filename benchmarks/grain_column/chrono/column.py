"""Chrono: rigid grains with hard contacts (no springs), like the Contact Dynamics method of the paper. python column.py SHAPE SEED [GRAINS]
Chrono works in 3D: the discs are balls kept in one plane, with the mass and inertia of discs."""
import json, sys, time
import numpy as np, pychrono as ch
from grains import *
a, seed, n = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else N; t0 = time.time(); x, y, d, R0 = rain(a, seed, n); H = n*np.pi/4/.82/(2*R0); dt = 4e-3
S = ch.ChSystemNSC(); S.SetNumThreads(1); S.SetGravitationalAcceleration(ch.ChVector3d(0, -1, 0)); S.SetCollisionSystemType(ch.ChCollisionSystem.Type_BULLET); ch.ChCollisionModel.SetDefaultSuggestedEnvelope(.02); ch.ChCollisionModel.SetDefaultSuggestedMargin(.01); q = ch.ChSolverPSOR(); q.SetMaxIterations(80); q.EnableWarmStart(True); S.SetSolver(q); S.SetMaxPenetrationRecoverySpeed(.5); S.SetMinBounceSpeed(.1)
stuff = ch.ChContactMaterialNSC(); stuff.SetRestitution(BOUNCE); stuff.SetFriction(.1); balls = []
for i in range(n):
    b = ch.ChBodyEasySphere(d[i]/2, 1., False, True, stuff); m = np.pi/4*d[i]**2; b.SetMass(m); b.SetInertiaXX(ch.ChVector3d(1, 1, 1)*(m*d[i]**2/8)); b.SetPos(ch.ChVector3d(x[i], y[i], 0)); S.Add(b); balls.append(b)
def wall(cx, cy, sx, sy): w = ch.ChBodyEasyBox(sx, sy, 4, 1, False, True, stuff); w.SetPos(ch.ChVector3d(cx, cy, 0)); w.SetFixed(True); S.Add(w); return w
wall(0, -1, 60*R0+200, 2); top = float(y.max()+5); sides = [wall(s*(R0+1), top/2, 2, top+2) for s in (-1, 1)]
def go(T):
    for k in range(int(round(T/dt))):
        S.DoStepDynamics(dt)
        if k % 25: continue
        for b in balls: p, v, w = b.GetPos(), b.GetPosDt(), b.GetAngVelParent(); b.SetPos(ch.ChVector3d(p.x, p.y, 0)); b.SetPosDt(ch.ChVector3d(v.x, v.y, 0)); b.SetAngVelParent(ch.ChVector3d(0, 0, w.z))          # stay in the plane
def state(): P = np.array([(b.GetPos().x, b.GetPos().y, b.GetPosDt().x, b.GetPosDt().y) for b in balls]); return P[:, 0], P[:, 1], .5*(P[:, 2]**2+P[:, 3]**2)
t = 0.
while True:
    go(5); t += 5; X, Y, e = state(); print("settling", t, e.mean(), round(time.time()-t0), "s", flush=True)
    if t > 3*np.sqrt(2*top) and e.mean() < 1e-4 or t > 400: break
stuff.SetFriction(MU); go(2); X, Y, e = state(); at, fill = shape(X, Y, d, R0); [S.Remove(w) for w in sides]; shots, T, every = [(0., X.astype("f4"), Y.astype("f4"))], 0., np.sqrt(2*H)/12
while True:
    go(every); T += every; X, Y, e = state(); shots.append((T, X.astype("f4"), Y.astype("f4")))
    if np.median(e) < 1e-5 and e.mean() < 1e-3 and T > 3*np.sqrt(2*H) or T > 15*np.sqrt(2*H)+50: break
half, high, inside = measure(X, Y, d, R0); r = dict(name=sys.argv[1], seed=seed, a=float(at), fill=float(fill), R0=R0, half=float(half), top=high, inside=inside, grains=n, time=T, settle=t, wall=time.time()-t0); json.dump(r, open(f"run_{sys.argv[1]}_{seed}.json", "w")); np.savez_compressed(f"fields_{sys.argv[1]}_{seed}.npz", d=d, R0=R0, t=[q[0] for q in shots], x=[q[1] for q in shots], y=[q[2] for q in shots]); print("RESULT", r, flush=True)
