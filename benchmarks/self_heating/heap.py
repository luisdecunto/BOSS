"""A heap that heats itself (Frank-Kamenetskii 1939): a slow reaction makes heat, faster when it is warmer, and the heat leaks out through the surface. Shared by the tools: exact limits, search for the limit, ignition in time.
Temperature T counts from the surface, in units in which the reaction runs e times faster per 1. Lengths in half thicknesses (radii). laplace(T) + d exp(T) = 0, T = 0 at the surface. d grows with the size of the heap squared. Above a certain d there is no steady state: the heap ignites."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
SHAPES = ("slab", "roll", "ball", "cube"); FORM = dict(slab=0, roll=1, ball=2)
def exact(shape):
    """limit and temperature in the middle there, from the ordinary equation for a slab, an endless roll and a ball: with y = r sqrt(d exp(T0)) all solutions fall on one curve"""
    j = FORM[shape]; s = solve_ivp(lambda y, q: [q[1], -np.exp(q[0])-j*q[1]/y], (1e-6, 30), [0., -1e-6/(j+1)], rtol=1e-11, atol=1e-13, dense_output=True, method="DOP853").sol; d = lambda y: y*y*np.exp(s(y)[0]); b = minimize_scalar(lambda y: -d(y), bounds=(.5, 6), method="bounded", options=dict(xatol=1e-10)); return float(d(b.x)), float(-s(b.x)[0])
def exact_time(shape, d, top=8., n=800):
    """time until the middle reaches the temperature top, along the radius with fine cells"""
    j = FORM[shape]; r = np.linspace(0, 1, n+1); m = (r[1:]+r[:-1])/2; vol = np.diff(np.r_[0, m, 1]**(j+1))/(j+1); f = lambda t, T: np.r_[(np.diff(np.r_[0, m**j*np.diff(T)/np.diff(r), 0])/vol+d*np.exp(T))[:-1], 0.]; e = lambda t, T: T[0]-top; e.terminal = True
    return float(solve_ivp(f, (0, 50), np.zeros(n+1), method="BDF", rtol=1e-8, atol=1e-10, events=e, jac_sparsity=sp.diags([1, 1, 1], [-1, 0, 1], shape=(n+1, n+1), dtype=float)).t_events[0][0])
class Heap:
    """K: heat flow, M: heat store, react(T): amount and slope of the reaction, all for the unknowns inside; mid: number of the unknown in the middle"""
    def __init__(s, K, M, react, mid): s.K, s.M, s.react, s.mid = K.tocsc(), M.tocsc(), react, mid
    def limit(s):
        """follows the steady states by the temperature in the middle, not by d, so that the turning point is no obstacle"""
        T = np.zeros(s.K.shape[0]); d = .5; rows = []
        for top in np.arange(.2, 2.61, .2):
            for _ in range(30):
                f, A = s.react(T); lu = sl.splu((s.K-d*A).tocsc()); a, b = lu.solve(d*f-s.K@T), lu.solve(f); dd = (top-T[s.mid]-a[s.mid])/b[s.mid]; T = T+a+dd*b; d += dd
                if abs(dd)+np.abs(a+dd*b).max() < 1e-11: break
            else: raise SystemExit("no convergence")
            rows.append((top, d))
        t, q = np.array(rows).T; from scipy.interpolate import CubicSpline; c = CubicSpline(t, q); b = brentq(c.derivative(), .8, 2.); return float(c(b)), float(b), t.tolist(), q.tolist()
    def ignite(s, d, top=8., dt=.01, stop=6., shots=None):
        """in time, second order, until the middle reaches top; steps get shorter as it gets hotter. Returns times and temperatures of the middle"""
        T = np.zeros(s.K.shape[0]); t = 0.; H = [(0., 0.)]; shots is not None and shots.append((0., T.copy())); g = 1-.5**.5; rate = lambda U: d*s.react(U)[0]-s.K@U
        def stage(B, h):                                     # B + h g k(U) = M U, with Newton
            U = T.copy()
            for _ in range(20):
                f, A = s.react(U); x = sl.spsolve((s.M+h*g*(s.K-d*A)).tocsc(), B-s.M@U+h*g*(d*f-s.K@U)); U = U+x
                if np.abs(x).max() < 1e-9: return U
            return None
        while T[s.mid] < top and t < stop:
            h = min(dt, .05*np.exp(-T[s.mid])/d*4); U = stage(s.M@T, h); V = stage(s.M@T+h*(1-g)*rate(U), h); T = V; t += h; H.append((t, float(T[s.mid]))); shots is not None and shots.append((t, T.copy()))
        return np.array(H)
def main(build, mesh_unknowns):
    """build(shape): Heap and number of unknowns"""
    t0 = time.time(); out = {}; big = 0
    for shape in SHAPES:
        h, n = build(shape); big = max(big, n); d, T, top, D = h.limit(); out[shape] = dict(limit=d, middle=T, temperatures=top, sizes=D, unknowns=n)
        if shape in FORM: e, m = exact(shape); out[shape].update(exact=e, middle_exact=m)
        print("RESULT", shape, {k: v for k, v in out[shape].items() if k not in ("temperatures", "sizes")}, "%.0f s" % (time.time()-t0), flush=True)
        if shape == "roll":
            H = h.ignite(2.2); i = np.interp(8., H[:, 1], H[:, 0]); L = h.ignite(1.9, stop=5., dt=.03); out["time"] = dict(size=2.2, ignites=float(i), exact=exact_time("roll", 2.2), cool=float(L[-1, 1]), hot=H.tolist(), calm=L[::5].tolist()); print("RESULT ignition of the roll at 2.2:", i, out["time"]["exact"], "at 1.9 it stays at", L[-1, 1], flush=True)
    json.dump(dict(out, unknowns=big, wall=time.time()-t0), open("heap.json", "w"))
