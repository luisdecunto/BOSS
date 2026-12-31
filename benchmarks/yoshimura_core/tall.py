"""A long thin cylinder over a rigid core, pushed together, as in the experiment of Seffen and Stott (2014). Shared by the tools. Lengths / radius of the shell, stresses / E. Donnell shell as in shell.py, x along the axis, y around.
Half the circumference is calculated, 0 < y < pi; the other half is its mirror image. So any whole number of diamonds around fits."""
import json, os, sys, time
import numpy as np, scipy.sparse as sp
NU, THIN, LONG, GAP = .34, float(os.environ.get("THIN", 200)), float(os.environ.get("LONG", 322/51.2)), float(os.environ.get("GAP", .024)); H = 1/THIN; DEEP = GAP/(1+GAP); NAME = f"{100*GAP:.1f}"+(f"_wall{THIN:.0f}" if THIN != 200 else "")+os.environ.get("LABEL", "")          # Mylar; radius / thickness; length; gap = radius of the shell / radius of the core - 1
END, AMP, HOURS = float(os.environ.get("END", .04)), float(os.environ.get("AMP", .3)), float(os.environ.get("HOURS", 1e9)); CLASSIC = H/np.sqrt(3*(1-NU**2)); STEP = float(os.environ.get("STEP", .06))*CLASSIC
def dents(x, y, seed=3):
    """what a wrapped sheet is not: perfectly round. Random waves of all lengths down to the buckles, largest value AMP x thickness, zero at the ends"""
    g = np.random.default_rng(seed); X, Y = np.meshgrid(np.linspace(0, LONG, 400), np.linspace(0, np.pi, 200), indexing="ij"); M = int(round(8*LONG)); m, n = np.meshgrid(np.arange(1, M+1), np.arange(25), indexing="ij"); a = g.normal(size=m.shape)/(1+(n/14)**2+(m/6/LONG)**2); f = lambda x, y: np.einsum("mi,mn,ni->i", np.sin(np.pi*np.outer(np.arange(1, M+1), x)/LONG), a, np.cos(np.outer(np.arange(25), y))); big = np.abs(np.sin(np.pi*np.outer(X[:, 0], np.arange(1, M+1))/LONG)@a@np.cos(np.outer(np.arange(25), Y[0]))).max(); return AMP*H*f(np.ravel(x), np.ravel(y))/big
def push(s, drag=float(os.environ.get("DRAG", 1e-2)), small=1e-5):
    """Pushes the ends together step by step. A little drag, as in thick air, carries the shell through the snaps. Goes on where an earlier run stopped."""
    keep = f"state_{NAME}.npz"
    t0 = time.time(); q, last, e, st, out, pic = np.zeros(s.n), np.zeros(s.n), 0., STEP, [], []; f = s.free; D = drag*H*s.mass
    if os.path.exists(keep): z = np.load(keep); q, last, e, st, out, pic = z["q"], z["last"], float(z["e"]), float(z["st"]), z["out"].tolist(), [(a, b) for a, b in zip(z["pe"], z["pw"])]; print("goes on at", e, flush=True)
    def save(): np.savez("tmp_"+keep, q=q, last=last, e=e, st=st, out=np.array(out), pe=[p[0] for p in pic], pw=np.array([p[1] for p in pic])); os.replace("tmp_"+keep, keep)
    spent = out[-1][5] if out else 0.
    while e < END*(1-1e-9) and time.time()-t0 < HOURS*3600:
        d = min(st, END-e); c = STEP/d; z = q+last*(d/STEP if st > .3*STEP and len(out) > 2 else 0); z[s.fixed] = 0; z[s.top] = -(e+d)*LONG; ok, R = False, []
        for it in range(14):
            r, K = s.system(z); r = (r+c*(D@(z-q)))[f]; n = np.abs(r).max()
            if it and n < 1e-9*H: ok = True; break
            R.append(n)
            if not np.isfinite(n) or it > 4 and n > .3*min(R[1:-2]): break          # it does not get better: shorter step
            u = s.factor((K+c*D)[f][:, f])(r); z[f] -= min(1., 4*H/max(np.abs(u[s.isw]).max(), 1e-30))*u
        if not ok:
            st = d/3
            if st < STEP*small: print("stuck at", e, flush=True); break
            continue
        last = (z-q)*STEP/d; q = z; e += d; w = s.grid(q); out.append((e, s.stress(q)/CLASSIC, it, *look(w), spent+time.time()-t0)); st = min(STEP, st*(1.6 if it < 6 else 1. if it < 9 else .7))
        if not pic or e-pic[-1][0] > END/250: pic.append((e, w.astype("f4")))
        if len(out) % 5 == 0: print(f"{100*e:.4f} % shorter, force {out[-1][1]:.4f}, {out[-1][3]:.1f} around, dented {100*out[-1][4]:.0f} %, {it} steps, {out[-1][5]:.0f} s", flush=True)
        if len(out) % 25 == 0: save()
    save(); O = np.array(out); W = np.array([p[1] for p in pic]); np.savez_compressed(f"fields_{NAME}.npz", e=[p[0] for p in pic], w=W, x=np.linspace(0, LONG, W.shape[1]), y=np.linspace(0, np.pi, W.shape[2])); M = measured(100*GAP); far = O[:, 0] > .012; r = dict(gap=100*GAP, radius_to_wall=THIN, end=float(e), around=float(O[far, 3].mean()) if far.any() else None, e=O[:, 0].tolist(), force=O[:, 1].tolist(), around_all=O[:, 3].tolist(), dented=O[:, 4].tolist(), he=[p[0] for p in pic], h=[high(p[1]) for p in pic], unknowns=s.n, wall=float(O[-1, 5]))
    r["around_paper"] = float(M["around"][0][1]); H_ = np.array([(a, b, np.interp(a, r["he"], r["h"])) for a, b in M["height"] if a <= e]); r["heights"] = H_.tolist(); json.dump(r, open(f"tall_{NAME}.json", "w")); print("RESULT", {k: v for k, v in r.items() if not isinstance(v, list) or k == "heights"}, flush=True)
def measured(gap):
    import csv
    d = {"around": [], "height": []}
    for k, g, e, v in csv.reader(l for l in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "seffen2014.csv")) if l[0] not in "#k"):
        if abs(float(g)-gap) < .01: d[k].append((float(e or 0), float(v)))
    return d
def high(w):
    """height of a diamond: rows of dents are staggered, so along the axis the pattern repeats after two rows. Wavelength of the strongest wave along the axis, among those that also go around"""
    v = np.concatenate([w, w[:, -2:0:-1]], 1); a = np.abs(np.fft.fft(np.fft.rfft(v, axis=1)*np.hanning(len(v))[:, None], 4096, axis=0))[:2048, 3:20]; k = np.arange(2048)/4096/(LONG/(len(v)-1)); p = (a**2).sum(1); p[k < .4] = 0
    return float(1/k[p.argmax()]) if -w.min() > DEEP/3 else 0.
def look(w):
    """diamonds around: at every height where the shell is dented, the wave with the most weight; their mean. And how much of the length is dented (deeper than a third of the gap)"""
    hit = (-w).max(1) > DEEP/3
    if not hit.any(): return 0., 0.
    v = np.concatenate([w, w[:, -2:0:-1]], 1); a = np.abs(np.fft.rfft(v-v.mean(1, keepdims=True), axis=1))[hit]; return float(np.average(a[:, 1:].argmax(1)+1, weights=a[:, 1:].max(1))), float(hit.mean())
if __name__ == "__main__":          # python tall.py: put the gaps together
    import glob
    d = {}
    for f in sorted(glob.glob("tall_*.json")): r = json.load(open(f)); d[f[5:-5]] = r; print(f, "to", round(100*r["end"], 2), "%, around", r["around"], "paper", r["around_paper"], "heights", [(round(a, 4), round(b, 2), round(c, 2)) for a, b, c in r["heights"]])
    for r in d.values(): r["around1"] = float(np.interp(.01, r["e"], r["around_all"])) if r["end"] > .0099 else None; r["dented1"] = float(np.interp(.01, r["e"], r["dented"])); q = [abs(c/b-1) for a, b, c in r["heights"]]; r["height_off"] = float(np.mean(q)) if q and r["end"] > .039 else None; r["around"] = r["around"] if r["end"] > .039 else None          # means only from runs that got to 4 %
    json.dump(d, open("tall.json", "w"))
