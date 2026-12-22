"""Aphros case of the bubble raft. python raft_conf.py CELLS_PER_DIAMETER DIR ['vof' for the standard method, which lets bubbles merge]"""
import os, shutil, sys
from raft_setup import *
n, d = int(sys.argv[1]), sys.argv[2]; method = sys.argv[3] if len(sys.argv) > 3 else "vofm"; os.makedirs(d); shutil.copy(os.environ["APHROS_BASE"], d+"/base.conf"); nx, ny = int(round(LX/D*n)), int(round(LY/D*n)); bx, by = (int(k) for k in os.environ.get("BLOCKS", "1 1").split()); assert nx % bx == ny % by == 0          # few large blocks: with many small ones most of the time is bookkeeping
gas = f"box {LX/2} {(HL+2*LY)/2} 0   1 {(2*LY-HL)/2} 1\n" + "".join(f"  sphere {x:.6g} {y:.6g} 0  {D/2}\n" for x, y in centres())
open(d+"/a.conf", "w").write(f'''include base.conf
set string backend native
set int openmp 1
set int spacedim 2
set int dim 2
set int px 1
set int py 1
set int bx {bx}
set int by {by}
set int bsx {nx//bx}
set int bsy {ny//by}
set double extent {max(LX, LY)}
set int hypre_periodic_x 1
set string bc_path inline "slipwall 0 0 0 {{ box 0 0 0 10 }}"
set string init_vf list
set string list_path "inline
  {gas}"
set double tmax {TEND}
set double dt0 1e-5
set double dtmax 1e-3
set double cfl .5
set double cfla .5
set double cflst .5
set double rho1 {RHO}
set double rho2 {RHOG}
set double mu1 {MU}
set double mu2 {MUG}
set double sigma {SIG}
set vect gravity 0 -{G} 0
set int vfsmooth 2
set int max_iter 1
set string fluid_solver proj
set string advection_solver {method}
set int sharpen 1
set double filterth .5
set int enable_color 1
set string linsolver_symm conjugate
set int hypre_symm_maxiter 3000
set double hypre_symm_tol 1e-4
set string dumpformat plain
set double dump_field_dt .01
set int dumpinit 1
set string dumplist vf
set double dump_traj_dt .01
set int dumppoly 0
set int dumppolymarch 1
set double dumppolymarch_fill 1
set int vtkbin 0
set int stat_step_every 100
set int report_step_every 100
''')
