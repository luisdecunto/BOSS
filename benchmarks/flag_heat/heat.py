"""The flapping flag in a hot channel (Soti, Bhardwaj, Sheridan 2015). Shared by the tools: mesh, numbers, Nusselt number. Lengths in m, time in s; cylinder diameter .1, mean speed 1.
Liquid enters cold (0), both walls are hot (1), cylinder and flag let no heat through. MODE: flag, plate (stiff), cylinder (no flag), channel (empty)."""
import json
import numpy as np
H, L, D, U, RF, MU, AL = .41, 4.1, .1, 1., 1e3, 1., 1e-3   # channel, mean speed, density, viscosity, heat diffusion (Prandtl number 1)
RS, MUS = 1e4, .5e6; LS = 4*MUS                             # flag: density, stiffness (Young's modulus 1.4e6, Poisson 0.4)
def make_mesh(mode, hb, hw):
    """hb: cells at the flag, hw: cells at the hot walls. Physical groups 1 liquid, 2 flag. The caller finalizes gmsh."""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; r = [(2, o.addRectangle(0, 0, 0, L, H))]; sol = []
    if mode != "channel": r = o.cut(r, [(2, o.addDisk(.2, .2, 0, .05, .05))])[0]
    if mode in ("flag", "plate"): b = o.cut([(2, o.addRectangle(.22, .19, 0, .38, .02))], [(2, o.addDisk(.2, .2, 0, .05, .05))])[0]
    if mode == "plate": r = o.cut(r, b)[0]
    if mode == "flag": sol = [t for _, t in o.fragment(r, b)[1][1]]
    o.synchronize(); gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2) if t not in sol], 1)
    if sol: gmsh.model.addPhysicalGroup(2, sol, 2)
    near = []
    for d, t in gmsh.model.getEntities(1):
        q = gmsh.model.getBoundingBox(d, t)
        if q[0] > .1 and q[3] < .7: near.append(t)          # cylinder and flag
    f = gmsh.model.mesh.field; walls = f"{hw}+.15*Min(y,{H}-y)"; corners = f"{hw/5}+.15*Sqrt(x*x+Min(y,{H}-y)^2)"; size = f"Min(Min({walls},{corners}),.04)"
    if near: f.add("Distance", 1); f.setNumbers(1, "CurvesList", near); f.setNumber(1, "Sampling", 200); size = f"Min({size},{hb}+.12*F1)"
    f.add("MathEval", 2); f.setString(2, "F", size); f.setAsBackgroundMesh(2)
    for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
    gmsh.model.mesh.generate(2); return gmsh
ramp = lambda t: .5*(1-np.cos(np.pi*t/2)) if t < 2 else 1.
SEC = np.unique(np.r_[0, np.geomspace(.002, .1, 12), np.linspace(.1, 1.2, 56), np.linspace(1.2, L-1e-6, 60)])          # sections along the channel
class Heat:
    """Collects samples in time. wall: places of the wall points; weight: integral of their shape functions."""
    def __init__(s, wall, weight): s.x, s.w, s.n, s.q, s.nu, s.dp, s.t, s.tot = wall, weight, 0, 0., 0., [], [], []
    def bulk(s, xy, tri, vx, T):
        """mean temperature of the liquid that flows through each section"""
        from matplotlib.tri import LinearTriInterpolator, Triangulation
        y = np.linspace(0, H, 83)[1:-1]; q = Triangulation(xy[:, 0], xy[:, 1], tri); X, Y = np.meshgrid(SEC, y, indexing="ij"); f = q.get_trifinder(); a, b = (LinearTriInterpolator(q, z, f)(X, Y).filled(0.) for z in (vx, vx*T)); return b.sum(1)/a.sum(1)
    def add(s, t, xy, tri, vx, T, flux, dp):
        """flux: integral of the heat flow through the wall times each shape function / diffusion; dp: integral of the pressure over the inlet minus outlet"""
        Tm = np.interp(s.x, SEC, s.bulk(xy, tri, vx, T)); nu = 2*H*flux/(1-Tm); s.n += 1; s.nu = s.nu+nu; s.q = s.q+flux; s.dp.append(dp/(RF*U*U*D)); s.t.append(t); s.tot.append(nu.sum()/(2*L))
    def result(s, period=None):
        """means over whole periods"""
        t, a, p = map(np.array, (s.t, s.tot, s.dp)); k = np.ones(len(t), bool)
        if period: k = t > t[-1]-np.floor((t[-1]-t[0])/period+1e-6)*period+1e-9
        o = np.argsort(s.x); e = np.linspace(0, L, 206); i = np.clip(np.digitize(s.x, e)-1, 0, 204); loc = np.bincount(i, s.nu/s.n, 205)/np.bincount(i, s.w, 205); m = k.sum()//2
        return dict(nusselt=float(a[k].mean()), nusselt_halves=[float(a[k][:m].mean()), float(a[k][m:].mean())], pumping=float(p[k].mean()), samples=int(k.sum()), x=((e[1:]+e[:-1])/2/D).tolist(), local=loc.tolist(), t=t.tolist(), history=a.tolist())
def exact_channel(n=400):
    """Empty channel: heat flow into a parabolic flow between hot plates without conduction along it (Graetz). Series from the eigenvalues of a fine finite-element problem. Returns the mean Nusselt number over the length and the pumping effort."""
    import scipy.linalg as sl
    from numpy.polynomial import legendre as le
    c = [le.Legendre.basis(2*j)-le.Legendre.basis(2*j+2) for j in range(60)]; y, w = le.leggauss(200); y, w = (y+1)/2, w/2; B = np.array([q(y) for q in c]); G = np.array([q.deriv()(y) for q in c]); v = 1.5*(1-y*y); K, M, b = (G*w)@G.T, (B*w*v)@B.T, (B*w*v).sum(1); lam, X = sl.eigh(K, M); a = (X.T@b)**2          # half height 1: bulk = sum a exp(-lam z)
    z1 = L*AL/(U*(H/2)**2); s = np.linspace(0, 1, 40001)[1:]; z = z1*s**3; E = np.exp(-np.outer(z, lam)); nu = 4*(E@(a*lam))/(E@a); f = nu*3*s*s; return float(((f[1:]+f[:-1])/2*np.diff(s)).sum()+f[0]*s[0]/2), 12*MU*U*L/H**2*H/(RF*U*U*D)
def period_of(t, y):
    """time between upward crossings of the middle, last seconds"""
    y = y-(y.max()+y.min())/2; w = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]; z = t[w]-y[w]*(t[w+1]-t[w])/(y[w+1]-y[w]); return float(np.diff(z).mean()) if len(z) > 1 else None
