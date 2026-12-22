"""Small helpers shared by the GetFEM tests."""
import json
import getfem as gf
import numpy as np


def load(msh, dim_ids):
    """Read a gmsh 2.2 file; keep the elements of the given physical volumes (or surfaces in 2D)."""
    m = gf.Mesh("import", "gmsh", msh); keep = np.unique(np.concatenate([m.region(r)[0] for r in dim_ids])); m.del_convex(np.setdiff1d(m.cvid(), keep)); return m


def faces(m, rid, test):
    """Region rid = outer faces whose points all satisfy test(points)."""
    F = m.outer_faces(); keep = [k for k, (c, f) in enumerate(F.T) if np.all(test(m.pts(m.pid_in_faces(np.array([[c], [f]])))))] if hasattr(m, "pid_in_faces") else [k for k, (c, f) in enumerate(F.T) if np.all(test(m.pts(m.faces_from_pid and face_pids(m, c, f))))]
    m.set_region(rid, F[:, keep]); return len(keep)


def face_pids(m, c, f):
    p, _ = m.pid_from_cvid(int(c)); q = m.pts(p); n = m.normal_of_face(int(c), int(f)); s = n @ q; return p[np.abs(s-s.max()) < 1e-9*max(1, np.abs(s).max())]


def residual(md, mim, expr, var, region=-1):
    """Derivative of the energy or weak form expr with respect to var (the internal nodal forces)."""
    r = gf.asm("generic", mim, 1, expr, region, md); a, n = md.interval_of_variable(var); return np.asarray(r)[a:a+n]


def solve(md, tol=1e-8, it=30, **kw):
    try: n, ok = md.solve("max_res", tol, "max_iter", it, "lsearch", "simplest", "alpha min", kw.get("alpha", .2))[0:2]; return int(n), bool(ok) and n < it
    except Exception as e: print("  solver:", str(e)[:160]); return 0, False


def save(name, d): json.dump(d, open(name+".json", "w"), indent=1, default=float); print("SAVED", name, {k: v for k, v in d.items() if not isinstance(v, (list, dict))}, flush=True)
