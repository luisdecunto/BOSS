"""Front of the dam break and speed of the bubble from the OpenFOAM fields. python foam_read.py dir..."""
import json, os, re, sys
import numpy as np
D = os.getcwd()+"/"; num = lambda s: np.array(re.search(r"internalField\s+nonuniform List<scalar>\s*\d+\s*\(([^)]*)\)", s)[1].split(), float)
def times(d): return sorted((float(a), a) for a in os.listdir(D+d) if re.fullmatch(r"[\d.e+-]+", a) and os.path.exists(f"{D}{d}/{a}/alpha.water"))
for d in sys.argv[1:]:
    if d.startswith("dam"):
        n2, n = int(d[3]), int(d.split("_")[1]); nx = 13*n; a = .05715; T, Z, H, V = [], [], [], []
        for t, s in times(d):
            al = num(open(f"{D}{d}/{s}/alpha.water").read()).reshape(-1, nx); ny = len(al); dy = (1.3 if n2 == 1 else 1.15)*n2*a/ny; row = al[0]; k = np.where(row > .5)[0]; k = k[-1] if len(k) else 0
            z = (k+.5+((row[k]-.5)/(row[k]-row[k+1]) if k+1 < nx else 0))/n; T.append(np.sqrt(n2)*t*np.sqrt(9.81/a)); Z.append(z); H.append(al[:, 0].sum()*dy/(n2*a)); V.append(al.sum()*dy*a/n)
        T, Z, H = map(np.array, (T, Z, H)); T0 = {1: .8, 2: 1.19}[n2]; u = np.maximum.accumulate(Z)+1e-9*np.arange(len(Z)); shift = T0-np.interp(1.44, u, T); data = np.array([l.split(",") for l in open(os.environ["BLOSS_DATA"]+"/front.csv") if l[0] in "12"], float); q = data[data[:, 0] == n2]; Ts = np.interp(q[:, 1], u, T)+shift; ok = q[:, 1] < Z.max(); e = (Ts/q[:, 2]-1)[ok & (q[:, 1] > 1.5)]; inside = ((Ts >= q[:, 3]) & (Ts <= q[:, 4]))[ok & (q[:, 1] > 1.5)]
        top = np.array([l.split(",") for l in open(os.environ["BLOSS_DATA"]+"/top.csv") if l[0] in "12"], float); p = top[top[:, 0] == n2]; tau = np.interp(-p[:, 1], -np.minimum.accumulate(H)+1e-9*np.arange(len(H)), T/np.sqrt(n2)); lag = np.mean((p[:, 2]-tau)[(p[:, 1] < .9) & (p[:, 1] > .5)])
        U = np.gradient(Z, T); r = dict(case=d, cells=int(al.size), shift=float(shift), mean_time_error=float(e.mean()), rms_time_error=float(np.sqrt((e**2).mean())), points=int(len(e)), inside_scatter=int(inside.sum()), speed=float(np.polyfit(T[(Z > 3) & (Z < 9)], Z[(Z > 3) & (Z < 9)], 1)[0]), speed_measured=float(np.polyfit(q[q[:, 1] >= 3, 2], q[q[:, 1] >= 3, 1], 1)[0]), start_lag=float(lag), volume_change=float(V[-1]/V[0]-1), T=(T+shift).tolist(), Z=Z.tolist(), tau=(T/np.sqrt(n2)).tolist(), H=H.tolist(), compare=np.c_[q[:, 1], q[:, 2:5], Ts].tolist())
    else:
        dia, mu, rho, Um, Re = map(float, open(D+d+"/case.txt").read().split()); t, y, vol = [], [], []; sys.stderr = open(os.devnull, "w")
        n = int(d.split("_")[2]); n1, nz, n3 = int(1.25*n), 9*n, (int(.8*n) if d[:4] == "wide" else int(.62*n)); R1, Z = 1.25*dia, 9*dia; r1 = (np.arange(n1)+.5)/n1*R1; z = (np.arange(nz)+.5)/nz*Z
        for tt, s in times(d): g = 1-num(open(f"{D}{d}/{s}/alpha.water").read())[:n1*nz].reshape(nz, n1); w = g*r1[None]; near = z < Z*.97; t.append(tt); y.append((w[near]*z[near, None]).sum()/w[near].sum()); vol.append(w.sum())
        t, y = np.array(t), np.array(y); v = np.gradient(y, t); k = (t > .6*t[-1]) & (y < 7.5*dia); U = np.polyfit(t[k], y[k], 1)[0]; h = [0, 0]; last = np.where(k)[0][-1]; g = 1-num(open(f"{D}{d}/{times(d)[last][1]}/alpha.water").read())[:n1*nz].reshape(nz, n1); wid = 2*max((r1[np.where(q > .5)[0][-1]] for q in g if (q > .5).any()), default=0)/dia; ax_ = z[(g > .5).any(1)]; hei = (ax_[-1]-ax_[0])/dia
        r = dict(case=d, cells=(n1+n3)*nz, Re=float(rho*U*dia/mu), Re_measured=Re, error=float(U/Um-1), speed=float(U), rise_diameters=float((y[last]-y[0])/dia), width_over_d=float(wid), height_over_d=float(hei), volume_change=float(vol[last]/vol[0]-1), t=t.tolist(), v=v.tolist(), y=(y/dia).tolist())
    json.dump(r, open(f"{d}.json", "w")); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, list)}, flush=True)
