"""The air bubble of Bhaga and Weber (1981) in Aphros, in 3D: a quarter of the bubble, two planes of symmetry. Square tank with walls, same cross-section as the round one of the experiment (radius 146 mm).
The gas is only 100 times lighter and thinner than the liquid: with real air the solution blows up.
python bubble3d.py LIQUID CELLS_PER_DIAMETER [END: part of the full time]"""
import csv, json, os, shutil, subprocess, sys, time
import numpy as np
c, n, part = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.; q = {r["case"]: r for r in csv.DictReader(l for l in open(os.path.join(os.environ["BOSS_DATA"], "bubble.csv")) if l[0] != "#")}[c]; E, M, Re = (float(q[k]) for k in ("E", "M", "Re"))
D = (6*9.3e-6/np.pi)**(1/3); rho, g = 1350., 9.81; sig = g*D*D*rho/E; mu = (M*rho*sig**3/g)**.25; U = Re*mu/rho/D; Z, zc = 9*D, 1.5*D; W = 5*D; tend = min(5.5*D/U, 12*np.sqrt(D/g)); d = f"{c}{n}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); shutil.copy(os.environ["APHROS_BASE"], d+"/base.conf"); t0 = time.time(); k = 2; assert 9*n % k == 0
open(d+"/a.conf", "w").write(f'''include base.conf
set string backend native
set int openmp 1
set int spacedim 3
set int dim 3
set int px 1
set int py 1
set int pz 1
set int bx 1
set int by 1
set int bz {k}
set int bsx {5*n}
set int bsy {5*n}
set int bsz {9*n//k}
set double extent {Z:.10g}
set string bc_path inline "
symm {{ box 0 {W/2} {Z/2} 1e-8 10 10 }}
symm {{ box {W/2} 0 {Z/2} 10 1e-8 10 }}
wall 0 0 0 {{ box {W} {W/2} {Z/2} 1e-8 10 10 }}
wall 0 0 0 {{ box {W/2} {W} {Z/2} 10 1e-8 10 }}
wall 0 0 0 {{ box {W/2} {W/2} 0 10 10 1e-8 }}
wall 0 0 0 {{ box {W/2} {W/2} {Z} 10 10 1e-8 }}
"
set string init_vf list
set string list_path "inline
  sphere 0 0 {zc:.10g} {D/2:.10g}"
set double tmax {tend*part:.8g}
set double dt0 1e-5
set double dtmax 2e-3
set double cfl .5
set double cfla .5
set double cflst .5
set double rho1 {rho}
set double rho2 {rho/100}
set double mu1 {mu:.8g}
set double mu2 {mu/100:.8g}
set double sigma {sig:.8g}
set vect gravity 0 0 -{g}
set int max_iter 1
set string fluid_solver proj
set string advection_solver vof
set int enable_color 1
set string linsolver_symm conjugate
set int hypre_symm_maxiter 1000
set double hypre_symm_tol 1e-3
set string dumplist
set double dump_field_dt 1e10
set double dump_traj_dt {tend/50:.8g}
set int dumppoly 0
set int dumppolymarch 1
set int stat_step_every 1
''')
code = subprocess.call([os.environ.get("APHROS", "ap.mfer"), "a.conf"], cwd=d, stdout=open(d+"/run.log", "w"), stderr=subprocess.STDOUT); assert code == 0, open(d+"/run.log").read()[-800:]
L = [l.split() for l in open(d+"/stat.dat")]; s = {k: np.array([float(r[i]) for r in L[1:]]) for i, k in enumerate(L[0])}; t, z, v = s["t"], s["c2.z"], s["v2.z"]; w = (t > .6*t[-1]) & (z < 7.5*D); u = float(np.polyfit(t[w], z[w], 1)[0]) if w.sum() > 3 else float(v[-1]); j = max(1, len(t)//300)
r = dict(case=c, cells_per_diameter=n, cells=5*n*5*n*9*n, Re=rho*u*D/mu, Re_measured=Re, error=u/U-1, Re_end=float(rho*v[-1]*D/mu), rise_diameters=float((z[-1]-z[0])/D), volume_change=float(s["vol2"][-1]/s["vol2"][0]-1), steps=len(t), wall=time.time()-t0, t=t[::j].tolist(), v=v[::j].tolist()); json.dump(r, open(f"aphros_{c}_{n}.json", "w")); print("RESULT", {a: b for a, b in r.items() if not isinstance(b, list)})
