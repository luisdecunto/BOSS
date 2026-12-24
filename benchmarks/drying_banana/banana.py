"""A slice of banana dries in warm air: water moves by diffusion, evaporates at the surface and cools the slice. Shared by the tools. Values of Kumar et al. (Table 1, eq. 3-19); nothing is fitted.
Water content M in kg per kg dry banana. A quarter of the cut is calculated (axis and middle plane are symmetric); both faces and the rim dry."""
import csv, json, os
import numpy as np
RAD, HALF, M0, ME, T0, AIR = .018, .002, 4., .29, 38., 60.  # radius, half thickness (m); water at the start and in balance with the air; temperatures
D, RHO, HFG = 2.41e-10, 980., 2358600.; DRY = RHO/(1+M0)    # diffusion m2/s, density of fresh banana, heat of evaporation; kg dry banana per m3
RA, VIS, CPA, KA, L = 1.073, 1.78e-5, 1005.04, .0287, .036  # air; the paper prints a viscosity of 1.78e-4, ten times that of air, which we take for a misprint
def transfer(v):                                            # heat (W/m2/K) and water transfer (m/s) for a flat plate, eq. 13, 15, 17-19
    re, pr, sc = RA*v*L/VIS, CPA*VIS/KA, VIS/RA/D; return .664*re**.5*pr**(1/3)*KA/L, .332*re**.5*sc**(1/3)*D/L
wet = lambda M: 100*M/(1+M)                                 # percent of water in the slice
CP = "(0.811*({w})**2-24.75*({w})+1742)"; COND = "(0.006*({w})+0.12)"          # eq. 7, 8
TIMES = np.r_[0, np.cumsum(np.r_[np.full(40, 1.5), np.full(40, 6.), np.full(60, 30.), np.full(464, 60.)])]          # s, up to 500 min
def judge(runs, wall, unknowns):
    """runs[v] = dict(t in s, water = mean, middle, temp = mean temperature)"""
    R = [r for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/banana.csv") if l[0] != "#")]; c = lambda k: np.array([float(r[k]) for r in R]); m = c("minutes"); a, b = runs[.7], runs[.5]; W = np.interp(m*60, a["t"], a["water"]); T = np.interp(m*60, b["t"], b["temp"])
    i = m > 0; d = dict(water_error=float(np.abs(W-c("water"))[i].mean()/c("water")[i].mean()), water_bias=float((W-c("water"))[i].mean()/c("water")[i].mean()), comsol_error=float(np.abs(c("comsol")-c("water"))[i].mean()/c("water")[i].mean()), against_comsol=float(np.abs(W-c("comsol"))[i].mean()/c("comsol")[i].mean()), temp_error=float(np.abs(T-c("temperature"))[i].mean()/(AIR-T0)), temp_60=float(T[3]), temp_coldest=float(min(b["temp"])), heat_transfer=transfer(.5)[0], water_60=float(W[3]), unknowns=unknowns, wall=wall)
    print("RESULT", {k: round(v, 5) for k, v in d.items()}); json.dump(dict(d, runs={str(k): {q: list(map(float, z)) for q, z in v.items()} for k, v in runs.items()}), open("banana.json", "w"))
