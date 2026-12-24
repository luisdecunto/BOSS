"""LAMMPS: a chain of beads with springs, and stiff damped contact between beads that touch. python slinky_lmp.py"""
from lammps import lammps
from slinky import *
t0 = time.time(); runs = {}; HARD = 3e3; NEAR = 4
def go(s, fall, T, out):
    kc = HARD*s.kb; dt = .06*(s.mb/kc)**.5; every = max(1, round(out/dt)); dt = out/every; c = (kc*s.mb)**.5/s.mb*1.4142; L = lammps(cmdargs=["-screen", "none", "-log", "none"]); r = .5*s.gap; dens = s.mb/(4/3*np.pi*r**3)
    L.commands_string(f"""units cgs
atom_style hybrid sphere bond
atom_modify map array sort 0 0
boundary f f f
newton off
comm_modify vel yes
region box block -1 1 -1 1 {-3*s.length} {.2*s.length}
create_box 1 box bond/types 1 extra/bond/per/atom 2 extra/special/per/atom 4
special_bonds lj/coul 1 1 1
pair_style gran/hooke {kc} NULL {c} NULL 0 0
pair_coeff * *
bond_style harmonic
bond_coeff 1 {s.kb/2} {s.r0}
timestep {dt}
neighbor {NEAR*s.gap} nsq
neigh_modify every 20 delay 0 check yes
comm_modify cutoff {.1*s.length}
"""); X = np.c_[np.zeros((s.n, 2)), s.z]; L.create_atoms(s.n, None, [1]*s.n, X.ravel().tolist()); L.command(f"set type 1 diameter {s.gap}"); L.command(f"set type 1 density {dens}"); [L.command(f"create_bonds single/bond 1 {i} {i+1} special no") for i in range(1, s.n)]; L.command("special_bonds lj/coul 1 1 1"); L.command("group top id 1"); L.command("fix 1 all nve/sphere"); L.command(f"fix 2 all gravity {G} vector 0 0 -1"); z = lambda: np.ctypeslib.as_array(L.gather_atoms("x", 1, 3)).reshape(-1, 3)[:, 2].copy()
    if not fall: L.command("fix 3 top setforce 0 0 0"); L.command(f"velocity all set 0 0 0"); L.commands_string("\n".join(f"set atom {i+1} vz {-.12*s.length*np.sin(np.pi/2*i/s.n)}" for i in range(s.n)))
    L.command("run 0"); t, Z = [0.], [z()]
    for i in range(round(T/out)): L.command(f"run {every} pre {'yes' if i == 0 else 'no'} post no"); t.append((i+1)*out); Z.append(z())
    return np.array(t), np.array(Z)
for k in SLINKY: s = Spring(k); t, z = go(s, True, 1.15*s.end, 5e-4); ts, zs = go(s, False, 3.4*s.period, 4e-3); runs[k] = (t, z, ts, zs[:, -1]); print(k, "%.0f s" % (time.time()-t0), flush=True)
judge(runs, time.time()-t0)
