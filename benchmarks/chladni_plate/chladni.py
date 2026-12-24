"""Sand figures of a free square plate (Chladni 1787, Ritz 1909). Shared by the tools: sorting the vibrations by their symmetry, comparison with the tables.
Side 1, bending stiffness 1, mass per area 1. Then the table value w is simply 2 pi x frequency."""
import csv, json, os, time
import numpy as np
NU = dict(exact=.3, ritz=.225); COUNT = dict(exact=44, ritz=110)                                          # Poisson's ratio of the two tables, number of vibrations to calculate
def shape(W):
    """W: deflection on a regular grid of points, first index along x. Its symmetry: s+, s-, a+, a- or pair"""
    p = lambda V: float((W*V).sum()/(W*W).sum()); x, y, d = p(W[::-1]), p(W[:, ::-1]), p(W.T)
    if x*y > .9: return ("s" if x > 0 else "a")+("+" if d > 0 else "-")
    return "pair"
def judge(run, unknowns):
    """run(nu, count): list of (w, W) without the three free movements of the plate"""
    t0 = time.time(); D = os.environ["BLOSS_DATA"]; R = [r for r in csv.DictReader(l for l in open(D+"/frequencies.csv") if l[0] != "#")]; tones = json.load(open(D+"/tones.json")); out = {}; keep = {}
    for src, nu in NU.items():
        S = [(w, shape(W), W) for w, W in sorted(run(nu, COUNT[src]), key=lambda q: q[0])]; mine = {k: [q for q in S if q[1] == k] for k in ("s+", "s-", "a+", "a-", "pair")}; mine["pair"] = mine["pair"][::2]; rows, lost = [], []
        for r in R:                                          # each value of the table with the nearest vibration of the same shape
            if r["source"] != src: continue
            k, w0 = r["shape"], float(r["w"]); w, _, W = min(mine[k], key=lambda q: abs(q[0]-w0)); q = dict(shape=k, table=w0, w=float(w), error=float(w/w0-1))
            if abs(q["error"]) < .05: rows.append(q); keep[f"{src}_{k}_{w0:g}"] = W
            else: lost.append(q)
        top = S[-1][0] if src == "exact" else 300; E = [abs(q[0]/v-1) for k in mine for q, v in zip(mine[k], tones[src][k]) if v < top-5]; e = np.abs([q["error"] for q in rows]); out[src] = dict(rows=rows, lost=lost, mean=float(e.mean()), worst=float(e.max()), low=float(np.mean([a for a, q in zip(e, rows) if q["table"] < 250])), tones=len(E), worst_tone=float(max(E)), lowest=float(S[0][0])); print("RESULT", src, {k: v for k, v in out[src].items() if k != "rows"}, "compared", len(rows), flush=True)
    json.dump(dict(out, unknowns=unknowns, wall=time.time()-t0), open(os.environ.get("HERE", ".")+"/chladni.json", "w")); np.savez_compressed(os.environ.get("HERE", ".")+"/shapes.npz", **{k: np.asarray(v, "f4") for k, v in keep.items()})
