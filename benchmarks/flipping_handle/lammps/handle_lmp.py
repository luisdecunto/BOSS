"""LAMMPS: 33 beads that move as one rigid body (fix rigid/nve). python handle_lmp.py"""
from lammps import lammps
from handle import *
t0 = time.time(); L = lammps(cmdargs=["-screen", "none", "-log", "none"]); every = round(OUT/STEP); L.commands_string(f"""units lj
atom_style atomic
atom_modify map array sort 0 0
boundary f f f
region box block -5 5 -5 5 -5 5
create_box 1 box
mass 1 1.0
pair_style zero 0.5
pair_coeff * *
neighbor 0.3 bin
timestep {STEP}
"""); L.create_atoms(len(BEADS), None, [1]*len(BEADS), BEADS.ravel().tolist(), np.cross(SPIN, BEADS).ravel().tolist()); L.command("neigh_modify exclude type 1 1"); L.command("fix 1 all rigid/nve single"); ts, R = [], []
def look():
    X = np.ctypeslib.as_array(L.gather_atoms("x", 1, 3)).reshape(-1, 3); X = X-X.mean(0); M = X.T@BEADS@np.diag([1/INERTIA[1], 1/INERTIA[0], 0]); M[:, 2] = np.cross(M[:, 0], M[:, 1]); return M
L.command("run 0")
for i in range(round(END/OUT)+1):
    if i: L.command(f"run {every} pre no post no")
    ts.append(i*OUT); R.append(look())
judge(np.array(ts), np.array(R), time.time()-t0)
