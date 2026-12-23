"""Chrono: rigid grains with hard contacts (no springs), like the Contact Dynamics method of the paper. python column.py SHAPE SEED [GRAINS]
Chrono works in 3D: the discs are balls kept in one plane, with the mass and inertia of discs."""
import json, os, sys, time
import numpy as np, pychrono as ch
from grains import *
a, seed, n = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else N; t0 = time.time(); x, y, d, R0 = rain(a, seed, n); H = n*np.pi/4/.82/(2*R0); dt = 4e-3
S = ch.ChSystemNSC(); S.SetNumThreads(1); S.SetGravitationalAcceleration(ch.ChVector3d(0, -1, 0)); S.SetCollisionSystemType(ch.ChCollisionSystem.Type_BULLET); ch.ChCollisionModel.SetDefaultSuggestedEnvelope(.02); ch.ChCollisionModel.SetDefaultSuggestedMargin(.01); q = ch.ChSolverPSOR(); q.SetMaxIterations(80); q.EnableWarmStart(False); S.SetSolver(q); S.SetMaxPenetrationRecoverySpeed(.5); S.SetMinBounceSpeed(.1)
stuff = ch.ChContactMaterialNSC(); stuff.SetRestitution(BOUNCE); stuff.SetFriction(.1); balls = []
for i in range(n):
    b = ch.ChBodyEasySphere(d[i]/2, 1., False, True, stuff); m = np.pi/4*d[i]**2; b.SetMass(m); b.SetInertiaXX(ch.ChVector3d(1, 1, 1)*(m*d[i]**2/8)); b.SetPos(ch.ChVector3d(x[i], y[i], 0)); S.Add(b); balls.append(b)
def wall(cx, cy, sx, sy): w = ch.ChBodyEasyBox(sx, sy, 4, 1, False, True, stuff); w.SetPos(ch.ChVector3d(cx, cy, 0)); w.SetFixed(True); S.Add(w); return w
# Floor and walls are rows of blocks of about 8 grains. With one long block the collision search is not exact enough: grains sink in a little and are thrown out, which adds energy.
top = float(y.max()+5); j = int((20*R0+100)/8)+1; [wall(8*k, -4, 8, 8) for k in range(-j, j+1)]; sides = [wall(s*(R0+4), 8*k+4, 8, 8) for s in (-1, 1) for k in range(int(top/8)+1)]
def go(T):
    for k in range(int(round(T/dt))):
        S.DoStepDynamics(dt)
        if k % 25: continue
        for b in balls: p, v, w = b.GetPos(), b.GetPosDt(), b.GetAngVelParent(); b.SetPos(ch.ChVector3d(p.x, p.y, 0)); b.SetPosDt(ch.ChVector3d(v.x, v.y, 0)); b.SetAngVelParent(ch.ChVector3d(0, 0, w.z))          # stay in the plane
def state(): P = np.array([(b.GetPos().x, b.GetPos().y, b.GetPosDt().x, b.GetPosDt().y) for b in balls]); return P[:, 0], P[:, 1], .5*(P[:, 2]**2+P[:, 3]**2)
save = f"state_{sys.argv[1]}_{seed}.npz"; t = 0.          # a run that was stopped goes on from here
def keep(): np.savez("tmp_"+save, p=[(b.GetPos().x, b.GetPos().y, b.GetPosDt().x, b.GetPosDt().y, b.GetAngVelParent().z) for b in balls], T=T, at=at, fill=fill, t=[q[0] for q in shots], x=[q[1] for q in shots], y=[q[2] for q in shots]); os.replace("tmp_"+save, save)
def place(P): [(b.SetPos(ch.ChVector3d(*map(float, p[:2]), 0)), b.SetPosDt(ch.ChVector3d(*map(float, p[2:4]), 0)), b.SetAngVelParent(ch.ChVector3d(0, 0, float(p[4])))) for b, p in zip(balls, P)]
every = np.sqrt(2*H)/12
if os.path.exists(save): q = np.load(save); stuff.SetFriction(MU); [S.Remove(w) for w in sides]; place(q["p"]); T, at, fill = float(q["T"]), float(q["at"]), float(q["fill"]); shots = list(zip(q["t"], q["x"], q["y"])); print("goes on at", T, flush=True)
else:
    while True:
        go(5); t += 5; X, Y, e = state(); print("settling", t, e.mean(), round(time.time()-t0), "s", flush=True)
        if t > 3*np.sqrt(2*top) and e.mean() < 1e-4 or t > 400: break
    stuff.SetFriction(MU); go(2); X, Y, e = state(); print("stands", e.mean(), flush=True); at, fill = shape(X, Y, d, R0); [S.Remove(w) for w in sides]; shots, T = [(0., X.astype("f4"), Y.astype("f4"))], 0.
while True:
    go(every); T += every; X, Y, e = state(); shots.append((T, X.astype("f4"), Y.astype("f4"))); keep(); m = measure(X, Y, d, R0); print("falling", round(T, 2), "spread", round((m[0]-R0)/R0, 3), "height", round(m[1]/R0, 3), "energy with height", round(float((e+Y)[Y > -1].mean()), 3), "moving", e[Y > -1].mean(), np.median(e), round(time.time()-t0), "s", flush=True)
    on = Y > -1          # grains that rolled over the end of the floor do not count
    if np.median(e) < 1e-5 and e[on].mean() < 1e-3 and T > 3*np.sqrt(2*H) or T > 15*np.sqrt(2*H)+50: break
half, high, inside = measure(X, Y, d, R0); r = dict(name=sys.argv[1], seed=seed, a=float(at), fill=float(fill), R0=R0, half=float(half), top=high, inside=inside, grains=n, time=T, settle=t, wall=time.time()-t0); json.dump(r, open(f"run_{sys.argv[1]}_{seed}.json", "w")); np.savez_compressed(f"fields_{sys.argv[1]}_{seed}.npz", d=d, R0=R0, t=[q[0] for q in shots], x=[q[1] for q in shots], y=[q[2] for q in shots]); print("RESULT", r, flush=True)
