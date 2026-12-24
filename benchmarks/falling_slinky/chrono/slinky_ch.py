"""Chrono: a chain of beads with springs. Beads that touch are hard and do not bounce. python slinky_ch.py"""
import pychrono as ch
from slinky import *
t0 = time.time(); runs = {}; ch.ChCollisionModel.SetDefaultSuggestedMargin(.005); ch.ChCollisionModel.SetDefaultSuggestedEnvelope(.05)
def go(s, fall, T, dt, every):
    y = ch.ChSystemNSC(); y.SetCollisionSystemType(ch.ChCollisionSystem.Type_BULLET); y.SetGravitationalAcceleration(ch.ChVector3d(0, 0, -G)); q = ch.ChSolverPSOR(); q.SetMaxIterations(int(os.environ.get("ITER", 200))); q.EnableWarmStart(True); y.SetSolver(q); y.SetMaxPenetrationRecoverySpeed(20.); mat = ch.ChContactMaterialNSC(); mat.SetFriction(0); mat.SetRestitution(0); B = []
    for i in range(s.n):
        b = ch.ChBody(); b.SetMass(s.mb); b.SetInertiaXX(ch.ChVector3d(1, 1, 1)); b.SetPos(ch.ChVector3d(0, 0, float(s.z[i]))); b.AddCollisionShape(ch.ChCollisionShapeSphere(mat, s.gap/2)); b.EnableCollision(True); y.Add(b); B.append(b)
        if i: l = ch.ChLinkTSDA(); l.Initialize(B[-2], b, True, ch.VNULL, ch.VNULL); l.SetRestLength(float(s.r0)); l.SetSpringCoefficient(s.kb); l.SetDampingCoefficient(0); y.AddLink(l)
        if not fall: b.SetPosDt(ch.ChVector3d(0, 0, float(-.12*s.length*np.sin(np.pi/2*i/s.n))))
    if not fall: B[0].SetFixed(True)
    t, Z = [0.], [s.z.copy()]
    for i in range(round(T/dt)):
        y.DoStepDynamics(dt)
        if (i+1) % every == 0: t.append(y.GetChTime()); Z.append([b.GetPos().z for b in B])
    return np.array(t), np.array(Z)
D = float(os.environ.get("DT", 1e-4))
for k in SLINKY: s = Spring(k); t, z = go(s, True, 1.15*s.end, D, 5); ts, zs = go(s, False, 3.4*s.period, 2*D, 20); runs[k] = (t, z, ts, zs[:, -1]); print(k, "%.0f s" % (time.time()-t0), flush=True)
judge(runs, time.time()-t0)
