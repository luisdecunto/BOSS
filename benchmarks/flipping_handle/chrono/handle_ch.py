"""Chrono: one free body with the inertia of the handle, Runge-Kutta steps. python handle_ch.py"""
import pychrono as ch
from handle import *
t0 = time.time(); s = ch.ChSystemNSC(); s.SetGravitationalAcceleration(ch.ChVector3d(0, 0, 0)); b = ch.ChBody(); b.SetMass(len(BEADS)); b.SetInertiaXX(ch.ChVector3d(*INERTIA)); b.SetAngVelLocal(ch.ChVector3d(*SPIN)); s.Add(b); s.SetTimestepper(ch.ChTimestepperRungeKuttaExpl(s)); ts, R = [], []
for i in range(round(END/OUT)+1):
    if i: [s.DoStepDynamics(STEP) for _ in range(round(OUT/STEP))]
    r = b.GetRotMat(); ts.append(s.GetChTime()); R.append([[v.x, v.y, v.z] for v in (r.GetAxisX(), r.GetAxisY(), r.GetAxisZ())])
judge(np.array(ts), np.array(R).transpose(0, 2, 1), time.time()-t0)
