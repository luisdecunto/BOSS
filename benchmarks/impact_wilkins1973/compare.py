"""Collect the shots of this folder and compare the length after the impact with the measurement. Writes summary.json."""
import csv, glob, json, os
shots, metals = [], {}
for q in csv.DictReader(l for l in open(os.path.join(os.environ["BLOSS_DATA"], "impact.csv")) if l[0] != "#"):
    k = list(q.values()); f = glob.glob(f"impact*_{k[0]}_{k[1]}_{k[2]}_*.json"); d = json.load(open(f[0])) if f else {}; v = d.get("ratio"); m = float(k[3])
    if v is None and not f and not os.path.exists(f"log_{k[0]}_{k[2]}.txt") and not os.path.exists(f"log_{k[0]}_{k[1]}_{k[2]}.txt"): continue      # not attempted
    good = v is not None and .1 < v < 1.02 and d.get("status", "completed") == "completed" and v < 1.02*d.get("ratio_min", v)      # a real bar springs back by less than 1 %; a sudden jump means that the mesh folded
    shots.append(dict(metal=k[0], length_mm=float(k[1]), speed=float(k[2]), measured=m, computed=v if good else None, foot_mm=d.get("foot", d.get("foot_mm")) if good else None))
for m in dict.fromkeys(s["metal"] for s in shots):
    e = [abs(s["computed"]/s["measured"]-1) for s in shots if s["metal"] == m and s["computed"]]; metals[m] = dict(attempted=sum(s["metal"] == m for s in shots), completed=len(e), mean_error=sum(e)/len(e) if e else None, max_error=max(e) if e else None)
json.dump(dict(metals=metals, failed=[[s["metal"], s["length_mm"], s["speed"]] for s in shots if s["computed"] is None], shots=shots), open("summary.json", "w"), indent=1); print(metals)
