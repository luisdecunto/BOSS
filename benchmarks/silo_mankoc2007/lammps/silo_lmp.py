"""LAMMPS: beads as stiff springs with damping and friction (Hooke law with memory of the sliding). python silo_lmp.py OPENING [BEADS]"""
import lammps
from silo import *
D = float(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else N; t0 = time.time(); X = rain(n); K = float(os.environ.get("K", 5e4)); ln = -np.log(BOUNCE); G = 2*np.sqrt(2*K)*ln/np.sqrt(np.pi**2+ln**2); tc = np.pi/np.sqrt(2*K-G*G/4); dt = tc/22; law = f"hooke/history {K} {2/7*K} {G} {G/2} {MU} 1"; W = WIDTH/2; top = X[:, 2].max()+3
L = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]); do = lambda s: [L.command(c) for c in s.strip().split("\n")]
do(f"""units lj
atom_style sphere
newton off
comm_modify vel yes
boundary f f f
region box block {-W-2} {W+2} -1 1 -12 {top}
create_box 1 box""")
L.create_atoms(n, list(range(1, n+1)), [1]*n, X.ravel().tolist())
do(f"""neighbor .3 bin
neigh_modify delay 0 every 10 check yes
thermo 100000
thermo_modify lost ignore flush no
set group all diameter 1.0
set group all density {6/np.pi}
pair_style gran/{law}
pair_coeff * *
timestep {dt}
fix move all nve/sphere
fix down all gravity 1.0 vector 0 0 -1
fix panes all wall/gran {law} yplane {-GAP/2} {GAP/2}
fix sides all wall/gran {law} xplane {-W} {W}
region left block {-W-5} {-D/2} -3 3 -3 0 side out
region right block {D/2} {W+5} -3 3 -3 0 side out
region plug block {-D/2} {D/2} -3 3 -3 0 side out
fix floor1 all wall/gran/region {law} region left
fix floor2 all wall/gran/region {law} region right
fix plug all wall/gran/region {law} region plug""")
def state(): k = L.extract_global("nlocal"); return L.numpy.extract_atom("id")[:k].copy(), L.numpy.extract_atom("x")[:k].copy(), L.numpy.extract_atom("v")[:k].copy()
go = lambda t: L.command(f"run {int(round(t/dt))} post no"); t = 0.
while True:
    go(5.); t += 5; i, x, v = state(); e = .5*(v**2).sum(1).mean()
    if t > 40 and e < 2e-4 or t > 300: break
level = np.sort(x[:, 2])[int(.98*n)]; print(f"filled after {t:.0f}, level {level:.1f}, {n*np.pi/4/(WIDTH*level):.3f} of the area, {time.time()-t0:.0f} s", flush=True); L.command("unfix plug"); T, OUT, Q, V = [0.], [0], [], []; every = .1; k = 0; frames = 0.; end = goal(D)[1]
while OUT[-1] < end and T[-1] < 600:
    if T[-1] >= frames-1e-9: i, x, v = state(); P = np.full((n, 3), np.nan); P[i-1] = np.c_[x[:, 0], x[:, 2], np.hypot(v[:, 0], v[:, 2])]; Q.append(P.astype("f2")); V.append(T[-1]); frames += (1. if D > 8 else 2.5)
    go(every); T.append(T[-1]+round(every/dt)*dt); i, x, v = state(); OUT.append(n-int((x[:, 2] > -.5).sum()))
    if len(T) % 100 == 0: print(f"t {T[-1]:.1f} out {OUT[-1]} {time.time()-t0:.0f} s", flush=True)
result(D, T, OUT, time.time()-t0, beads=n, level=float(level), step=dt); np.savez_compressed(f"fields_{D:.2f}.npz", t=V, q=np.array(Q))
