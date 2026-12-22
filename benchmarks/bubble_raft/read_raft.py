"""Number of separate bubbles and their area over time. python read_raft.py openfoam|aphros DIR CELLS_PER_DIAMETER      writes raft_CELLS.json and the fields for the video"""
import csv, glob, json, os, re, sys
from raft_setup import *
kind, d, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); nx, ny = int(round(LX/D*n)), int(round(LY/D*n)); t, F, N, area, S = [], [], [], None, {}
if kind == "openfoam":
    for q, s in sorted((float(a), a) for a in os.listdir(d) if re.fullmatch(r"[\d.e+-]+", a) and os.path.exists(f"{d}/{a}/alpha.water")): t.append(q); F.append(np.array(re.search(r"internalField\s+nonuniform List<scalar>\s*\d+\s*\(([^)]*)\)", open(f"{d}/{s}/alpha.water").read())[1].split(), float).reshape(ny, nx)); N.append(count(F[-1]))
else:                                                       # Aphros gives every bubble a number and writes its area
    area = []
    for k, f in enumerate(sorted(glob.glob(d+"/vf_*.dat"))):
        F.append(1-np.array(open(f).read().split()[-nx*ny:], float).reshape(ny, nx)); t.append(float(re.search(r"t=([\d.]+) to traj_%04d" % k, open(d+"/run.log").read())[1])); B = {int(float(r["cl"])): float(r["vf"]) for r in csv.DictReader(open(f.replace("vf_", "traj_").replace(".dat", ".csv")))}; B.pop(0)
        L = open(f.replace("vf_", "sm_").replace(".dat", ".vtk")).read().split("\n"); at = lambda w: next(i for i, l in enumerate(L) if l.startswith(w)); i = at("POINTS"); P = np.array([l.split()[:2] for l in L[i+1:i+1+int(L[i].split()[1])]], "f4"); i = at("POLYGONS"); m = int(L[i].split()[1]); E = np.array([l.split()[1:3] for l in L[i+1:i+1+m]], int); i = at("SCALARS cl"); S[f"s{k}"] = P[E]; S[f"c{k}"] = np.array(L[i+2:i+2+m], float).astype("i2")          # outline of every bubble, for the video
        N.append(sum(a > .1*np.pi*D*D/4 for a in B.values())); area.append(B)
res = dict(cells=n, t=t, bubbles=N, bubbles_end=N[-1], at_01s=N[int(np.argmin(np.abs(np.array(t)-.1)))])
if area: k = area[0].keys(); res["largest_area_change"] = max(abs(area[-1].get(c, 0)/area[0][c]-1) for c in k); res["total_gas_change"] = sum(area[-1].values())/sum(area[0].values())-1
json.dump(res, open(f"raft_{n}.json", "w")); np.savez_compressed("fields_raft.npz", t=t, a=(np.array(F)*255).round().clip(0, 255).astype("u1"), n=N, **S); print("RESULT", kind, {k: v for k, v in res.items() if k not in ("t", "bubbles")}, N[::10])
