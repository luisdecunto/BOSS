"""Mean speed and fluctuations in a channel against the DNS of Moser, Kim and Mansour (1999), Re_tau 392. python read_channel.py       writes channel.json"""
import json, os, re
import numpy as np
D = os.environ["BOSS_DATA"]+"/"; M, R = np.loadtxt(D+"chan395.means"), np.loadtxt(D+"chan395.reystress"); y, U = M[:, 0], M[:, 2]; RE = 392.24; kd = R[:, 2:5].sum(1)/2; I = lambda f, x=y: float(((f[1:]+f[:-1])/2*np.diff(x)).sum()); out = {}
def field(p): s = open(p).read(); return np.array(re.search(r"internalField\s+nonuniform List<\w+>\s*\d+\s*\(\n(.*?)\n\)\s*;", s, re.S)[1].replace("(", "").replace(")", "").split(), float)
def last(d): return f"{d}/"+sorted((a for a in os.listdir(d) if re.fullmatch(r"\d+", a) and a != "0"), key=int)[-1]+"/"
def store(name, Y, u, e, ut_error=0., **kw):                # everything in units of the friction velocity and the half height
    ui = np.interp(y, np.r_[0, Y, 1], np.r_[0, u, u[-1]]); out[name] = dict(profile_error=I(np.abs(ui-U))/I(U), bulk=I(ui), bulk_dns=I(U), centre=float(u[-1]), centre_dns=float(U[-1]), friction_velocity_error=ut_error, energy_peak=float(e.max()) if e is not None else None, energy_peak_dns=float(kd.max()), y=Y.tolist(), u=u.tolist(), k=e.tolist() if e is not None else None, **kw); print("RESULT", name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items() if not isinstance(v, list)})
for m in ("kOmegaSST", "SpalartAllmaras", "LaunderSharmaKE"):
    if os.path.isdir(m): p = last(m); Y = field(p+"Cy"); o = np.argsort(Y); store(m, Y[o], field(p+"U").reshape(-1, 3)[o, 0], field(p+"k")[o] if os.path.exists(p+"k") and m != "SpalartAllmaras" else None)
for d in sorted(a for a in os.listdir(".") if a.startswith("les_") and os.path.isdir(a)):
    p = last(d); Y = field(p+"Cy").round(8); Um = field(p+"UMean").reshape(-1, 3)[:, 0]; P = field(p+"UPrime2Mean").reshape(-1, 6)          # xx xy xz yy yz zz
    half = np.minimum(Y, 2-Y).round(6); L = np.unique(half); av = lambda f: np.array([f[half == v].mean() for v in L]); s = np.where(Y > 1, -1, 1); u = av(Um); nu = 2e-5; ut = np.sqrt(nu*u[0]/L[0]); ub = .13764; g = [float(v) for v in re.findall(r"pressure gradient = ([\d.e+-]+)", open(d+"/run.log", errors="ignore").read())]; ut = np.sqrt(np.mean(g[len(g)//4:]))          # friction from the pressure gradient that keeps the flow going
    dns = ub/I(U); store(d, L, u/ut, av(P[:, 0]+P[:, 3]+P[:, 5])/2/ut**2, float(ut/dns-1), re_tau=float(ut/nu), uu=(av(P[:, 0])/ut**2).tolist(), vv=(av(P[:, 3])/ut**2).tolist(), ww=(av(P[:, 5])/ut**2).tolist(), uv=(av(P[:, 1]*s)/ut**2).tolist())
json.dump(out, open("channel.json", "w"))
