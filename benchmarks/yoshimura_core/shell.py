"""Thin cylinder shell, clamped at both ends and pushed together along its axis, with or without a rigid core inside. Shared by the tools. Lengths in units of the radius, stresses in units of E.
Donnell shell: ex = u,x + w,x^2/2, ey = v,y + w + w,y^2/2, g = u,y + v,x + w,x w,y (w outwards; x along the axis, y around)."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
NU = .3
def classic(h): return h/np.sqrt(3*(1-NU**2))                # critical stress of an endless cylinder
PAPER = {200: (12.3927, 12, 12.2711, 11), 300: (18.6683, 15, 18.4216, 15), 400: (24.7153, 18, 24.5734, 18), 500: (30.9620, 20, 30.8092, 20)}          # k = P L^2/(2 pi^3 E R h^3) and waves around, L/R = 1: finite elements, Galerkin (arXiv 2501.12475, table 1)
def k_of(stress, h, L): return stress*L**2/(np.pi**2*h**2)
def factor(K): return sl.splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.01, options=dict(SymmetricMode=True)).solve          # made for symmetric matrices
def critical(s, m=6):
    """s: shell with s.K0, s.G(q) (stiffness from the stress of a state), s.push (state after unit shortening), s.free, s.stress(q). Lowest critical stress and its number of waves"""
    q = s.push; f = s.free; K, G = s.K0[f][:, f].tocsc(), -s.G(q)[f][:, f].tocsc(); a = classic(s.h)/s.stress(q); lu = factor(K-.95*a*G); w, V = sl.eigsh(K, k=m, M=G, sigma=.95*a, OPinv=sl.LinearOperator(K.shape, lu)); i = np.argsort(w); out = []
    for j in i: z = np.zeros(s.n); z[f] = V[:, j]; out.append((float(w[j]*s.stress(q)), s.waves(z)))
    return out
TALL = 15.7245                                             # largest value of the sum below for seed 3
def dents(x, y, h, L, amp=.02, seed=3):
    """small random dents that every real shell has: waves of all lengths down to the buckles, largest value amp x thickness, zero at the ends"""
    g = np.random.default_rng(seed); z = 0*x
    for m in range(1, 9):
        for n in range(0, 25): a, b = g.normal(size=2); z = z+np.sin(m*np.pi*x/L)*(a*np.cos(n*y)+b*np.sin(n*y))/(1+(n/14)**2+(m/6)**2)
    return z*amp*h/TALL
def push(s, end, de, look=None, drag=1e-3, limit=3600., small=2e-5):
    """Push the ends together step by step, up to the share end of the length. A little drag (as in thick air) carries the shell through the snaps; steps get shorter when Newton's method struggles."""
    q = np.zeros(s.n); e, st, out, t0, last = 0., de, [], time.time(), np.zeros(s.n); D = drag*s.h*s.mass; f = s.free; top = s.top
    while e < end*(1-1e-9) and time.time()-t0 < limit:
        d = min(st, end-e); c = de/d; z = q+last*(d/de if len(out) > 2 and st > .3*de else 0); z[s.fixed] = 0; z[top] = -(e+d)*s.L; ok = False; old = None
        for it in range(14):
            r, K = s.system(z); r = r+c*(D@(z-q)); r = r[f]; n = np.abs(r).max()
            if it and n < 1e-10*s.h: ok = True; break
            if it > 3 and n > 30*old or not np.isfinite(n): break
            old = n; u = factor((K+c*D)[f][:, f])(r); a = min(1., 2.5*s.h/max(np.abs(u[s.isw]).max(), 1e-30)); z[f] -= a*u
        if not ok:
            st = d/2
            if st < de*small: print("stuck at", e); break
            continue
        last = (z-q)*de/d; q = z; e += d; out.append((e, s.stress(q)/classic(s.h), it)); look and look(e, q, out[-1]); st = min(de, st*(1.6 if it < 6 else 1. if it < 9 else .7))
    return np.array(out), q
GAP, END, STEP = float(os.environ.get("GAP", 4)), float(os.environ.get("END", .0085)), float(os.environ.get("STEP", .04))          # between shell and core, in thicknesses; largest shortening, share of the length; largest step, share of the critical shortening
def run(make, meshes, grid):
    """make(h, L, nx, ny): shell; meshes: {R/h: (nx, ny)}, the first one is pushed together too; grid(s, q): heights on a regular grid (x, y, w)"""
    t0 = time.time(); d = {}
    if "critical" in PARTS:
        for i, m in meshes.items(): s = make(1/i, 1., *m); c = critical(s); d[str(i)] = dict(k=k_of(c[0][0], 1/i, 1.), waves=c[0][1], share=c[0][0]/classic(1/i), paper=PAPER[i], unknowns=s.n, next=c[1:]); print("critical", i, {a: b for a, b in d[str(i)].items() if a != "next"}, "%.0f s" % (time.time()-t0), flush=True)
        json.dump(d, open("critical.json", "w"))
    for part in ("push", "free"):                              # over the core, and without a core
        if part not in PARTS: continue
        gap, fields = (GAP, "fields.npz") if part == "push" else (1e3, "fields_free.npz")
        i, L = 200, float(os.environ.get("LONG", 1)); h = 1/i; s = make(h, L, *meshes[i]); s.dent(lambda x, y: dents(x, y, h, L)); s.core(gap*h, 50*h); pic = []; t0 = time.time()
        def look(e, q, o):
            x, y, w = grid(s, q); pic.append((e, o[1], w.astype("f4"))); n = int(np.argmax(np.abs(np.fft.rfft(w[:, :-1] if np.isclose(y[0, -1], 2*np.pi) else w, axis=1)).sum(0)[1:])+1); print(f"{100*e:.4f} % shorter, force {o[1]:.4f}, {n} waves, deepest {-w.min()/h:.2f} h, {time.time()-t0:.0f} s", flush=True); pic[-1] += (n, float(-w.min()/h))
            if len(pic) % 20 == 0: np.savez_compressed(fields, x=x[:, 0], y=y[0], e=[p[0] for p in pic], s=[p[1] for p in pic], w=np.array([p[2] for p in pic]))
        push(s, END, STEP*classic(h), look, limit=1e9); x, y, _ = grid(s, np.zeros(s.n)); np.savez_compressed(fields, x=x[:, 0], y=y[0], e=[p[0] for p in pic], s=[p[1] for p in pic], w=np.array([p[2] for p in pic])); e, f, n, deep = (np.array([p[j] for p in pic]) for j in (0, 1, 3, 4)); j = int(f.argmax()); after = np.arange(len(e)) > j; at = lambda q: float(np.interp(q, e[after], f[after])); r = dict(peak=float(f[j]), at=float(e[j]), lowest=float(f[after].min()), waves=int(n[after][np.abs(e[after]-.0035).argmin()]), waves_end=int(n[-1]), force4=at(.004), force6=at(.006), rows=rows(pic[-1][2]), unknowns=s.n, wall=time.time()-t0, e=e.tolist(), force=f.tolist(), waves_all=n.tolist(), deep=deep.tolist()); json.dump(r, open(part+".json", "w")); print("RESULT", part, {a: b for a, b in r.items() if not isinstance(b, list)}, flush=True)
def rows(w):
    """rows of dents along the axis: local minima on the lines that run through the middle of the dents, both staggered sets together"""
    f = np.fft.rfft(w, axis=1); n = int(np.argmax(np.abs(f).sum(0)[1:])+1); a = np.abs(f[:, n]); return int(((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > .3*a.max())).sum())
PARTS = os.environ.get("PARTS", "critical push")          # of critical, push, free
