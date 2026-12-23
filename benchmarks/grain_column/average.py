"""Averages over the runs. python average.py"""
import glob, json
from grains import result
R = [json.load(open(f)) for f in sorted(glob.glob("run_*.json"))]; result(R, sum(r["wall"] for r in R))
