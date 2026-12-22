"""Flow rates and speeds from the OpenFOAM results (whole cross-section = 4 quarters)."""
import glob, json, os, re
import numpy as np
from paste import *
def field(p): s = open(p).read(); return np.array(re.search(r"internalField\s+nonuniform List<\w+>\s*\d+\s*\(\n(.*?)\n\)\s*;", s, re.S)[1].replace("(", "").replace(")", "").split(), float)
def case(d):
    q = [l.split("(")[1].split()[2].strip(")") for l in open(glob.glob(d+"/postProcessing/flow/0/*.dat")[0]) if l[0] != "#"]; q = np.array(q, float)*4/.05; t = max((a for a in os.listdir(d) if re.fullmatch(r"[\d.]+", a) and a != "0"), key=float); u = field(f"{d}/{t}/U").reshape(-1, 3)[:, 2]; return q[-1], float(abs(q[-1]/q[int(.9*len(q))]-1)), u, field(f"{d}/{t}/Cx"), field(f"{d}/{t}/Cy")
pipe, keep = {}, {}
for name, (ty, n) in FLUIDS.items(): q, dr, u, x, y = case("pipe_"+name); ex = speed(np.hypot(x, y), ty, n); pipe[name] = dict(flow=q, exact=flow(ty, n), error=q/flow(ty, n)-1, speed_error=float(np.abs(u-ex).max()/ex.max()), still_changing=dr, cells=len(u)); keep[name] = np.stack([x, y, u]); print("RESULT", name, pipe[name])
duct = []
for d in sorted(glob.glob("duct_*")+glob.glob("thin_*")): q, dr, u, x, y = case(d); duct.append(dict(yield_stress=float(d.split("_")[1]), nu0=1e2 if "thin" in d else 1e4, flow=q, top=float(u.max()), still_changing=dr)); keep[d] = np.stack([x, y, u]); print("RESULT", duct[-1])
np.savez_compressed("fields_foam.npz", **keep); json.dump(dict(pipe=pipe, duct=duct, newtonian=newtonian_duct()), open("paste_foam.json", "w"))
