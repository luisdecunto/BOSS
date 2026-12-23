"""Averages over the runs. python average.py [GRAINS]      with GRAINS: the runs in the folder n<GRAINS>, written to grains_<GRAINS>.json"""
import glob, json, os, sys
from grains import result
n = sys.argv[1] if len(sys.argv) > 1 else ""; R = [json.load(open(f)) for f in sorted(glob.glob((f"n{n}/" if n else "")+"run_*.json"))]; result(R, sum(r["wall"] for r in R))
if n: os.replace("grains.json", f"grains_{n}.json")
