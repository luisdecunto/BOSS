"""Density of the blast wave from Laghos against the exact solution. python read_blast.py CELLS ...      needs PyMFEM; writes blast.json and, from the folder video if it is there, the fields for the video"""
import glob, json, os, re, sys
import mfem.ser as mfem, numpy as np
from sedov import Blast
B = Blast(2); t = .8; R = B.radius(t); out = {}
for n in sys.argv[1:]:
    f = sorted(glob.glob(f"r{n}/blast_*_mesh"))[-1][:-5]; m = mfem.Mesh(f+"_mesh", 1, 1); g = mfem.GridFunction(m, f+"_rho"); ir = mfem.IntRules.Get(m.GetElementGeometry(0), 8); q = 3; rf = mfem.GlobGeometryRefiner.Refine(m.GetElementGeometry(0), q, 1).RefPts; r, d, w = [], [], []
    for e in range(m.GetNE()):
        T = m.GetElementTransformation(e)
        for i in range(ir.GetNPoints()): p = ir.IntPoint(i); T.SetIntPoint(p); x = T.Transform(p); r.append(np.hypot(x[0], x[1])); w.append(p.weight*T.Weight()); d.append(g.GetValue(e, p))
    r, d, w = map(np.array, (r, d, w)); ex = B(r, t)[1]; b = np.linspace(0, 1, 201); k = np.digitize(r, b)-1; prof = np.array([np.average(d[k == j], weights=w[k == j]) if (k == j).any() else np.nan for j in range(200)]); c = (b[1:]+b[:-1])/2; j = np.where(prof > (prof[np.isfinite(prof)].max()+1)/2)[0][-1]; h = prof[j:j+2]; mid = (np.nanmax(prof)+1)/2; pos = c[j]+(h[0]-mid)/(h[0]-h[1])*(c[1]-c[0])
    out[n] = dict(cells=int(n)**2, shock_radius=float(pos), shock_radius_exact=float(R), density_peak=float(np.nanmax(prof)), density_peak_exact=6., density_error=float((w*np.abs(d-ex)).sum()/(w*ex).sum()), mass_error=float((w*d).sum()/1.-1), steps=int(re.search(r"blast_(\d+)", f)[1]), r=c.tolist(), density=[None if np.isnan(v) else float(v) for v in prof]); print("RESULT", n, {a: v for a, v in out[n].items() if not isinstance(v, list)}, flush=True)
json.dump(out, open("blast.json", "w"))
if os.path.isdir("video"):                                  # python read_blast.py ... after Laghos ran in the folder video with -vs 25
    T = {int(a): float(b) for a, b in re.findall(r"step\s+(\d+),\s+t = ([\d.]+)", open("video/run.log").read())}; F = {}
    for f in sorted(glob.glob("video/blast_*_mesh")):
        k = int(re.search(r"blast_(\d+)_mesh", f)[1]); m = mfem.Mesh(f, 1, 1); g = mfem.GridFunction(m, f[:-5]+"_rho"); P, V = [], []
        for e in range(m.GetNE()):
            X = m.GetElementTransformation(e)
            for i in range(rf.GetNPoints()): p = rf.IntPoint(i); X.SetIntPoint(p); P.append(X.Transform(p)); V.append(g.GetValue(e, p))
        F[f"x{len(F)//3}"] = np.array(P, "f4")[:, :2]; F[f"v{len(F)//3}"] = np.array(V, "f4"); F[f"t{len(F)//3}"] = T.get(k, 0.)
    np.savez_compressed("fields_blast.npz", q=q+1, **F); print(len(F)//3, "frames")
