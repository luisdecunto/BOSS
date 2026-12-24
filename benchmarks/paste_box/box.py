"""A box full of paste, with a lid that slides (Syrakos, Georgiou and Alexandrou 2013). Shared by the tools: grid, steps, evaluation. No inertia. Bingham paste, smoothed as in the paper (Papanastasiou, M = 400).
The flow is the one that needs the least power: potential  g^2/2 + Bn (g + exp(-M g)/M)  with the shear rate g, over all flows that keep their volume. It is found with Newton's method; every step is shortened until the power falls."""
import csv, json, os, sys, time
import numpy as np
M = 400.; N = int(os.environ.get("N", 48)); BN = (0., .5, 1., 2., 5., 10., 20., 50., 100., 200.); BN = sorted(set(BN)|set(np.geomspace(.1, 200, 44).round(3))) if os.environ.get("FIELDS") else BN          # more steps for the video; N cells in each direction; steps of the yield stress
s = np.linspace(-1, 1, N+1); LINE = (1+np.tanh(1.6*s)/np.tanh(1.6))/2                                    # grid lines, closer at the walls
def newton(system, power, z, free, tol=1e-8):
    """system(z): residual and a function that solves the linear equations; power(z): what must fall"""
    p = power(z)
    for i in range(80):
        r, solve = system(z); d = np.zeros(len(z)); d[free] = solve(-r[free]); size = np.abs(d).max()/np.abs(z+d).max(); a = 1.
        while a > 1e-4:
            q = power(z+a*d)
            if q <= p+1e-10*abs(p): break
            a /= 2
        z = z+a*d; p = q
        if size < tol: return z, i+1
    raise SystemExit("no convergence, last step %.1e" % size)
def judge(name, runs, unknowns, wall):
    """runs: {Bn: dict(u(y): speed along x = .5, centre=(height of the vortex on x = .5, stream function there), solid=share of the box that does not flow)}"""
    R = [tuple(map(float, r.values())) for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/speed.csv") if l[0] != "#")]; out = {}; yy = np.linspace(0, 1, 201)
    for bn, q in runs.items():
        o = dict(centre=float(q["centre"][0]), circulation=float(q["centre"][1]), solid=float(q["solid"]), y=yy.tolist(), u=np.round(q["u"](yy), 6).tolist()); T = np.array([(y, u) for b, y, u in R if b == bn])
        if len(T): v = q["u"](T[:, 0]); top = T[T[:, 1].argmin()]; o.update(error=float(np.sqrt(np.mean((v-T[:, 1])**2))/-top[1]), back=float(q["u"](top[:1])[0]), back_paper=float(top[1]))
        out[f"{bn:g}"] = o; print("RESULT Bn", bn, {k: v for k, v in o.items() if k not in "yu"}, flush=True)
    json.dump(dict(runs=out, unknowns=unknowns, wall=wall), open("box.json", "w"))
