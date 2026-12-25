"""Chrono: beads as rigid bodies with hard contacts and friction, no springs. python silo_ch.py OPENING [BEADS]"""
import pychrono as ch
from silo import *
D = float(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else N; t0 = time.time(); X = rain(n); dt = float(os.environ.get("DT", 5e-3)); W = WIDTH/2; V3 = ch.ChVector3d
S = ch.ChSystemNSC(); S.SetNumThreads(1); S.SetGravitationalAcceleration(V3(0, 0, -1)); S.SetCollisionSystemType(ch.ChCollisionSystem.Type_BULLET); ch.ChCollisionModel.SetDefaultSuggestedEnvelope(.02); ch.ChCollisionModel.SetDefaultSuggestedMargin(.01); s = ch.ChSolverPSOR(); s.SetMaxIterations(int(os.environ.get("ITER", 60))); s.EnableWarmStart(False); S.SetSolver(s); S.SetMaxPenetrationRecoverySpeed(.5); S.SetMinBounceSpeed(.1); m = ch.ChContactMaterialNSC(); m.SetRestitution(BOUNCE); m.SetFriction(MU); B = []
for x in X: b = ch.ChBodyEasySphere(.5, 6/np.pi, False, True, m); b.SetPos(V3(*map(float, x))); S.Add(b); B.append(b)
def box(x, y, z, a, b, c): w = ch.ChBodyEasyBox(a, b, c, 1, False, True, m); w.SetPos(V3(x, y, z)); w.SetFixed(True); S.Add(w); return w
top = X[:, 2].max()+5; H = 10.; nz = int(top/H)+1; nx = int(WIDTH/H)          # walls and floor from blocks of 10 beads: the collision search is not exact enough for very large ones
for s_ in (-1, 1):
    [box((i+.5)*H-W, s_*(GAP/2+2), (k+.5)*H-3, H, 4, H) for i in range(nx) for k in range(nz+1)]; [box(s_*(W+2), 0, (k+.5)*H-3, 4, 8, H) for k in range(nz+1)]; L_ = W-D/2; q = int(np.ceil(L_/H)); [box(s_*(D/2+(i+.5)*L_/q), 0, -1.5, L_/q, 8, 3) for i in range(q)]
plug = box(0, 0, -1.5, D, 8, 3)
def go(T): [S.DoStepDynamics(dt) for _ in range(int(round(T/dt)))]
def state(): return np.array([(p.x, p.z, v.x, v.z) for b in B for p, v in ((b.GetPos(), b.GetPosDt()),)])
t = 0.; OUT, T, Q, V, gone = [0], [0.], [], [], 0
while True:
    go(5.); t += 5; q = state(); e = .5*(q[:, 2]**2+q[:, 3]**2).mean(); print(f"filling {t:.0f} energy {e:.2e} {time.time()-t0:.0f} s", flush=True)
    if t > 40 and e < 2e-4 or t > 300: break
level = np.sort(q[:, 1])[int(.98*n)]; print(f"level {level:.1f}, {n*np.pi/4/(WIDTH*level):.3f} of the area", flush=True); S.Remove(plug); frames, end, ids = 0., goal(D, 1800)[1], np.arange(n)
while OUT[-1] < end and T[-1] < 600:
    if T[-1] >= frames-1e-9: P = np.full((n, 3), np.nan); P[ids] = np.c_[q[:, 0], q[:, 1], np.hypot(q[:, 2], q[:, 3])]; Q.append(P.astype("f2")); V.append(T[-1]); frames += (1. if D > 8 else 2.5)
    go(.1); T.append(T[-1]+round(.1/dt)*dt); q = state(); OUT.append(gone+int((q[:, 1] <= -.5).sum()))
    if len(T) % 20 == 0:          # beads far below leave the calculation
        far = q[:, 1] < -10
        if far.any(): [S.Remove(b) for b, f in zip(B, far) if f]; B = [b for b, f in zip(B, far) if not f]; ids = ids[~far]; q = q[~far]; gone += int(far.sum())
    if len(T) % 100 == 0: print(f"t {T[-1]:.1f} out {OUT[-1]} {time.time()-t0:.0f} s", flush=True)
result(D, T, OUT, time.time()-t0, 1800, beads=n, level=float(level), step=dt); np.savez_compressed(f"fields_{D:.2f}.npz", t=V, q=np.array(Q))
