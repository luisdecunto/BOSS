"""A clamped round rubber sheet is blown up like a balloon (Treloar 1944). Axisymmetric, incompressible. Shared by the tools: size, two rubber laws, mesh, measuring, judging. Lengths in mm, stress in kg/cm2.
Rubber laws: "ogden", three terms with the numbers that Ogden (1972) found from Treloar's measurements on the same rubber; "neo", one number, G = 4 kg/cm2, given by Treloar himself."""
import csv, json, os
import numpy as np
RAD, THICK, MMHG = 12.5, .82, 735.56                        # 1 kg/cm2 = 735.56 mm of mercury
LAWS = {"ogden": ((6.3, 1.3), (.012, 5.), (-.1, -2.)), "neo": ((4., 2.),)}           # (mu, alpha): W = sum mu/alpha (a**alpha+b**alpha+c**alpha-3) for the principal stretches a, b, c
RIM = .5                                                    # the outermost 0.5 mm always follows the simple law: at the sharp corner of the clamp the strain has no limit, and the three-term law finds no balance there
HEIGHTS = np.r_[np.arange(.25, 12, .25), np.arange(12, 61, .5)]                        # the height of the pole is prescribed, the pressure is a result: it first goes up and then down
def mesh(nr, nz):                                           # points (r, z), 9-node order is left to the tools; finer towards the clamp
    s = np.linspace(0, 1, nr+1); return RAD*(1-(1-s)**1.3), np.linspace(0, THICK, nz+1)
def path(state, solve, record):
    """Follows the sheet to every height. state: vector with all unknowns and the air pressure at its end; solve(first guess, height) -> vector or None; halves the step where no balance is found."""
    old, h0, before, hb = state, 0., None, 0.
    for goal in HEIGHTS:
        h = goal
        while True:
            guess = old if before is None else old+(old-before)*(h-h0)/(h0-hb); new = solve(guess.copy(), h)
            if new is None:
                h = (h0+h)/2
                if h-h0 < 2e-3: raise SystemExit(f"no balance above height {h0}")
                continue
            before, hb, old, h0 = old, h0, new, h
            if h >= goal-1e-12: break
            h = min(goal, h+(h0-hb)*1.5)
        if record(new, goal) > 4.6: return
def read(r, ur, uz):                                        # from the outer surface: stretch between two marks 2 mm from the pole, radius of a circle through the points up to 5 mm
    o = np.argsort(r); r, ur, uz = r[o], ur[o], uz[o]; x, y = r+ur, THICK+uz; lam = 1+np.interp(2., r, ur)/2.; k = r <= 5.; A = np.c_[2*y[k], np.ones(k.sum())]; c = np.linalg.lstsq(A, x[k]**2+y[k]**2, rcond=None)[0]; return float(lam), float(np.sqrt(c[1]+c[0]**2))
def judge(runs, wall, unknowns):
    """runs[law] = dict(height, pressure in kg/cm2, stretch, radius in mm)"""
    D = [r for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/treloar1944.csv") if l[0] != "#")]; c = lambda k: np.array([float(r[k]) for r in D]); d = dict(unknowns=unknowns, wall=wall); lam = c("stretch")
    for law, q in runs.items():
        P, R, L = MMHG*np.array(q["pressure"]), np.array(q["radius"])/10, np.array(q["stretch"]); k = lam <= L.max(); p, r = np.interp(lam[k], L, P), np.interp(lam[k], L, R); d.update({law+"_top": float(P[L < 3].max()), law+"_top_stretch": float(L[L < 3][np.argmax(P[L < 3])]), law+"_pressure_error": float(np.abs(p-c("pressure")[k]).mean()/c("pressure")[k].mean()), law+"_radius_error": float(np.abs(r-c("radius")[k]).mean()/c("radius")[k].mean()), law+"_radius_least": float(R.min()), law+"_points": int(k.sum()), law+"_tension_error": float(np.abs(p*r-c("pressure")[k]*c("radius")[k]).mean()/(c("pressure")*c("radius"))[k].mean())})
    d.update(top=float(c("pressure").max()), radius_least=float(c("radius").min())); print("RESULT", {k: round(v, 4) for k, v in d.items()}); json.dump(dict(d, runs={a: {k: list(map(float, v)) for k, v in q.items()} for a, q in runs.items()}), open("balloon.json", "w"))
