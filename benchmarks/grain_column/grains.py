"""A column of round grains is released and spreads on a flat floor, in 2D. Shared by the tools: the grains, the measuring, the laws of the paper.
Units: mean grain diameter 1, mass of a disc of diameter 1 = pi/4, gravity 1. Column: half width R0, height a R0. Friction 1, half of the speed is lost at a collision (Staron and Hinch 2005)."""
import json
import numpy as np
MU, BOUNCE, N = 1., .5, 4000
spread = lambda a: 2.5*a if a < 2 else 3.25*a**.7            # (final half width - R0) / R0; fits through the paper's own calculations
height = lambda a: .65*a**.35 if a < 10 else 1.45             # final height / R0
def half_width(a, n=N, fill=.82): return float(np.sqrt(n*np.pi/4*1.0133/fill/(2*a)))          # so that the settled column has roughly the shape a
def rain(a, seed, n=N):
    """grains above each other between two walls, without contact, a little disordered: x, y, diameter (2/3 to 1 of the largest, mean 1)"""
    r = np.random.default_rng(seed); R0 = half_width(a, n); d = r.uniform(.8, 1.2, n); m = max(2, int(2*R0/1.3)); i = np.arange(n); x = -R0+(i % m+.5)*2*R0/m+r.uniform(-.04, .04, n); y = .7+(i//m)*1.3+r.uniform(-.04, .04, n); return x, y, d, R0
def measure(x, y, d, R0):
    """spread of the heap: from the grains that touch the main heap, on both sides; height: highest of them"""
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
    P = np.c_[x, y]; q = cKDTree(P).query_pairs(1.25, output_type="ndarray"); t = np.hypot(*(P[q[:, 0]]-P[q[:, 1]]).T) < .5*(d[q[:, 0]]+d[q[:, 1]])*1.02; q = q[t]; _, l = connected_components(csr_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(x), len(x))), directed=False); big = l == np.argmax(np.bincount(l)); L, Rr = (x-d/2)[big].min(), (x+d/2)[big].max(); return .5*(Rr-L), float((y+d/2)[big].max()), int(big.sum())
def reach(x, d, R0, part=.95):
    """distance from the middle that holds 95 % of the grains (by mass), as (distance - R0) / R0; does not hang on a single grain"""
    ok = np.abs(x) < 1e6; m = d[ok]**2; X = np.abs(x[ok]-(x[ok]*m).sum()/m.sum()); o = np.argsort(X); c = np.cumsum(m[o])/m.sum(); return float(X[o][np.searchsorted(c, part)]/R0-1)
def shape(x, y, d, R0): top = np.sort(y+d/2)[-max(3, int(R0/2)):].mean(); return top/R0, np.pi/4*(d**2).sum()/(2*R0*top)          # height / half width and filling of the settled column
def result(runs, wall):
    """runs: dicts with a (reached), seed, half, top, inside, R0; averages over the seeds of a column"""
    out = {}
    for k in sorted({r["name"] for r in runs}):
        q = [r for r in runs if r["name"] == k]; a = np.mean([r["a"] for r in q]); s = [(r["half"]-r["R0"])/r["R0"] for r in q]; h = [r["top"]/r["R0"] for r in q]; out[k] = dict(a=float(a), fill=float(np.mean([r["fill"] for r in q])), spread=float(np.mean(s)), spread_runs=list(map(float, s)), spread_paper=float(spread(a)), height=float(np.mean(h)), height_runs=list(map(float, h)), height_paper=float(height(a)), overlap=float(max(r.get("overlap", 0) for r in q)), **({"reach95": float(np.mean([r["reach95"] for r in q])), "reach95_runs": [r["reach95"] for r in q]} if "reach95" in q[0] else {})); print("RESULT", k, {p: v for p, v in out[k].items()}, flush=True)
    out["wall"] = wall; json.dump(out, open("grains.json", "w"), indent=1)
