"""Fatigue crack in a panel of aluminium 2024-T3 (Virkler et al. 1979: 68 equal tests). Shared by the tools: panel, load, growth law, stepping, judging. Lengths in mm, stress in MPa.
The growth law comes from other tests, on other sheets of the same alloy (Hudson, NASA TN D-5390, 1969, equation 6 and the table below it). Nothing is fitted to Virkler's tests.
Careful: that report defines its stress intensity without the factor sqrt(pi), k = K/sqrt(pi), in psi sqrt(inch), and da/dN in inches."""
import csv, json, os
import numpy as np
HALF, LONG, THICK, E, NU = 76.2, 279.4, 2.54, 71000., .33    # half width, half length, thickness of the panel; elastic constants of aluminium, plane stress (they cancel out in K)
PMAX, R = 5.25*4448.2216, .2; SMAX = PMAX/(2*HALF*THICK); DS = SMAX*(1-R); A0, A1 = 9., 49.8
KSI = 6.894757; UNIT = np.sqrt(25.4)*KSI*1e-3                # 1 psi sqrt(inch) in MPa sqrt(mm)
def rate(K):                                                 # growth per cycle, mm, for the largest K of the cycle, MPa sqrt(mm)
    k = K*(1-R)/np.sqrt(np.pi)/UNIT; return 25.4*3.22e-14*k**3.38/((1-R)*56600.-k)
def rate2(K): k = K/np.sqrt(np.pi)/UNIT; return 25.4*1.04e-19*k**1.15*(k*(1-R))**2.44          # equation 8 of the same report: how much the choice of the law matters
formula = lambda a: SMAX*np.sqrt(np.pi*a/np.cos(np.pi*a/2/HALF))*(1-.025*(a/HALF)**2+.06*(a/HALF)**4)          # Tada, accuracy 0.1 %
def grow(solve, da=1.2):
    """solve(a) -> K at the largest load. The crack grows by da per step; cycles from the mean of 1/rate, Simpson's rule with one more solution in the middle"""
    n = int(np.ceil((A1-A0)/da)); a = np.linspace(A0, A1, 2*n+1); K = np.array([solve(x) for x in a]); out = {}
    for name, f in (("cycles", rate), ("cycles_other_law", rate2)): q = 1/f(K); out[name] = np.r_[0, np.cumsum((q[:-2:2]+4*q[1::2]+q[2::2])/6*np.diff(a[::2]))].tolist()
    return dict(a=a[::2].tolist(), K=K[::2].tolist(), K_error=float(np.abs(K/formula(a)-1).max()), **out)
def judge(r, wall, unknowns):
    D = [q for q in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/virkler1979.csv") if l[0] != "#")]; a, N, sd = (np.array([float(q[k]) for q in D]) for k in ("a_mm", "cycles", "sd")); d = dict(wall=wall, unknowns=unknowns)
    for k, e in (("cycles", ""), ("cycles_other_law", "_other_law")): c = np.interp(a, r["a"], r[k]); d["mean_error"+e] = float(np.abs(c/N-1).mean()); d["life"+e] = float(c[-1]); d["in_sd"+e] = float(np.abs((c-N)/sd).mean())
    d.update(life_measured=float(N[-1]), whole=r["cycles"][-1], K_error=r["K_error"], scatter=float((sd/N).mean())); print("RESULT", {k: float(f"{v:.5g}") for k, v in d.items()}); json.dump(dict(d, **{k: v for k, v in r.items() if k != "K_error"}), open("fatigue.json", "w"))
