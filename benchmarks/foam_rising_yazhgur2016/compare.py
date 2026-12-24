"""Tall column against the curves of the paper, real column against the measurements. Writes compare.json."""
import csv, json, os
import numpy as np
C = [r for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/paper_curves.csv") if l[0] != "#")]; tall, real, out = json.load(open("rise_160_3.json")), json.load(open("rise_80_0.3.json")), {}
for n in ("SDS12_10", "SDS12_30", "SDS12_DOH3_10"):
    z, e = (np.array([float(r[k]) for r in C if r["run"] == n]) for k in ("z_m", "liquid")); q = tall[n]; d = np.interp(z, q["zz"], q["growing"])/e-1; M = np.array(real[n]["measured"]); s = np.interp(real[n]["z"], q["zz"], q["steady"])
    out[n] = dict(tall_against_paper=float(np.abs(d).mean()), real_against_experiment=real[n]["mean_error"], paper_formula_against_experiment=float(np.abs(s-M).mean()/M.mean()), amount_error=real[n]["amount_error"])
out["rigid_against_experiment"] = real["SDS12_10_rigid"]["mean_error"]; json.dump(out, open("compare.json", "w"), indent=1); print(json.dumps(out, indent=1))
