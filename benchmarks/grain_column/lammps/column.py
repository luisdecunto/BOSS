"""LAMMPS: grains as stiff springs with damping and friction (Hooke law with memory of the sliding). python column.py SHAPE SEED [GRAINS]"""
import json, sys, time
import lammps, numpy as np
from grains import *
a, seed, n = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else N; t0 = time.time(); x, y, d, R0 = rain(a, seed, n); K = 2e5; m = np.pi/4; me = m/2; ln = -np.log(BOUNCE); G = 2*np.sqrt(K/me)*ln/np.sqrt(np.pi**2+ln**2); tc = np.pi/np.sqrt(K/me-G*G/4); dt = tc/25          # stiffness, damping for the bounce, duration of a contact
L = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]); W = 40*R0+100; top = float(y.max()+5)
def do(s): [L.command(c) for c in s.strip().split("\n")]
law = f"hooke/history {K} {2/7*K} {G} {G/2} {{mu}} 1"
do(f"""units lj
atom_style sphere
dimension 2
newton off
boundary f f p
comm_modify vel yes
region box block {-W} {W} -2 {top} -.5 .5
create_box 1 box""")
L.create_atoms(n, list(range(1, n+1)), [1]*n, np.c_[x, y, 0*x].ravel().tolist()); L.command("neighbor .25 bin"); L.command("thermo_modify lost ignore flush no"); L.command("thermo 5000")          # single grains that roll far away may leave; L.command("neigh_modify delay 0 every 5 check yes")
for i in range(0, n): L.command(f"set atom {i+1} diameter {d[i]:.10g}")
PREP = .1                                                    # low friction while the grains rain down, so that the column gets as dense as in the paper (82 % filled)
do(f"""set group all density/disc 1.0
pair_style gran/{law.format(mu=PREP)}
pair_coeff * *
timestep {dt}
fix move all nve/sphere disc
fix down all gravity 1.0 vector 0 -1 0
fix flat all enforce2d
fix floor all wall/gran {law.format(mu=PREP)} yplane 0 NULL
fix sides all wall/gran {law.format(mu=PREP)} xplane {-R0} {R0}""")
def state():                                                # places and speeds, ordered by number; a grain that has left stays at a place far outside
    k = L.extract_global("nlocal"); i = L.numpy.extract_atom("id")[:k]-1; q, w = L.numpy.extract_atom("x")[:k], L.numpy.extract_atom("v")[:k]; X, Y, V = np.full(n, 1e6)+3*np.arange(n), np.zeros(n), np.zeros((n, 3)); X[i], Y[i], V[i] = q[:, 0], q[:, 1], w; return X, Y, V
def go(t): L.command(f"run {int(t/dt)}")
t = 0.; H = n*np.pi/4/.82/(2*R0)
while True:                                                 # let the column settle between the walls
    go(5); t += 5; X, Y, V = state(); e = .5*(V[:, :2]**2).sum(1).mean()
    if t > 3*np.sqrt(2*top) and e < 1e-5 or t > 400: break
do(f"""pair_style gran/{law.format(mu=MU)}
pair_coeff * *
unfix floor
fix floor all wall/gran {law.format(mu=MU)} yplane 0 NULL
unfix sides
fix sides all wall/gran {law.format(mu=MU)} xplane {-R0} {R0}"""); go(5); X, Y, V = state()
at, fill = shape(X, Y, d, R0); rest = e; L.command("unfix sides"); shots, T = [(0., X.astype("f4"), Y.astype("f4"))], 0.; every = np.sqrt(2*H)/12
while True:
    go(every); T += every; X, Y, V = state(); shots.append((T, X.astype("f4"), Y.astype("f4"))); near = np.abs(X) < 1e9; e = .5*(V[:, :2]**2).sum(1); slow = np.median(e) < 1e-6 and np.mean(e) < 2e-4
    if slow and T > 3*np.sqrt(2*H) or T > 15*np.sqrt(2*H)+50: break
half, high, inside = measure(X, Y, d, R0); r = dict(name=sys.argv[1], seed=seed, a=float(at), fill=float(fill), R0=R0, half=half, top=high, inside=inside, grains=n, time=T, settle=t, rest=rest, overlap=float(H/K*1.), wall=time.time()-t0); json.dump(r, open(f"run_{sys.argv[1]}_{seed}.json", "w")); np.savez_compressed(f"fields_{sys.argv[1]}_{seed}.npz", d=d, R0=R0, t=[q[0] for q in shots], x=[q[1] for q in shots], y=[q[2] for q in shots]); print("RESULT", r, flush=True)
