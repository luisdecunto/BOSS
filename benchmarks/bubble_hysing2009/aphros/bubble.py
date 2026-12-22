"""Rising bubble of Hysing et al. (2009), case 1, in Aphros. python bubble.py CELLS_ACROSS     writes the case, runs it and reads speed and height of the bubble"""
import json, os, shutil, subprocess, sys, time
n = int(sys.argv[1]); d = f"b{n}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); shutil.copy(os.environ["APHROS_BASE"], d+"/base.conf"); t0 = time.time()
open(d+"/a.conf", "w").write(f'''include base.conf
set string backend native
set int openmp 1
set int spacedim 2
set int dim 2
set int px 1
set int py 1
set int bx 1
set int by 1
set int bsx {n}
set int bsy {2*n}
set double extent 2
set string bc_path inline "
slipwall {{ box 0 1 0 1e-6 10 1 }}
slipwall {{ box 1 1 0 1e-6 10 1 }}
wall 0 0 0 {{ box .5 0 0 10 1e-6 1 }}
wall 0 0 0 {{ box .5 2 0 10 1e-6 1 }}
"
set string init_vf list
set string list_path "inline
  sphere .5 .5 0 .25"
set double tmax 3.0001
set double dt0 1e-5
set double dtmax 5e-3
set double cfl .5
set double cfla .5
set double cflst .5
set double rho1 1000
set double rho2 100
set double mu1 10
set double mu2 1
set double sigma 24.5
set vect gravity 0 -.98 0
set int max_iter 1
set string fluid_solver proj
set string advection_solver vof
set int enable_color 1
set string linsolver_symm conjugate
set int hypre_symm_maxiter 5000
set double hypre_symm_tol 1e-4
set string dumplist
set double dump_field_dt 10
set double dump_traj_dt 10
set int dumppoly 0
set int dumppolymarch 0
''')
assert subprocess.call([os.environ.get("APHROS", "ap.mfer"), "a.conf"], cwd=d, stdout=open(d+"/run.log", "w"), stderr=subprocess.STDOUT) == 0, open(d+"/run.log").read()[-500:]
L = [l.split() for l in open(d+"/stat.dat")]; q = {k: [float(r[i]) for r in L[1:]] for i, k in enumerate(L[0])}; v, y, t = q["v2.y"], q["c2.y"], q["t"]; k = v.index(max(v)); s = max(1, len(t)//200)          # phase 2 is the bubble
res = dict(cells=n, max_speed=v[k], time_max=t[k], height_end=y[-1]+v[-1]*(3-t[-1]), area_change=q["vol2"][-1]/q["vol2"][0]-1, steps=len(t), wall=time.time()-t0, t=t[::s], y=y[::s], v=v[::s]); json.dump(res, open(f"aphros_{n}.json", "w")); print("RESULT", {a: b for a, b in res.items() if a not in "tyv"})
