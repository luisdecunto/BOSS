"""Compare the thread runs of thread.py with Anna and McKinley (2001)."""
import json, os, sys, numpy as np
def read(tag, fluid):
    A = np.load(f"thread_{tag}.npy"); aT, tc, D, lZ, lm = {"oil": (1., 3.01, 3.042, None, None), "SM-1": (2.64, 1.556, 1.564, 3.7, 3.19), "SM-2": (2.55, 1.83, 1.364, 31.1, 27.8)}[fluid]; t = (A[:, 0]-1)/aT/tc; m = A[:, 6]; i = np.argmin(abs(t)); L = [l.split(",") for l in open(os.environ["BLOSS_DATA"]+"/curves.csv") if l.startswith(fluid)]; C = [(float(q[1]), float(q[2])) for q in L]; r = dict(tag=tag, D1=2e3*m[i], D1_measured=D, t_end=t[-1])
    if fluid == "oil": k = (t > 1) & (t < 4); r["alpha"] = float(-np.polyfit(t[k]*tc, 2*m[k], 1)[0]*32.5/2/.0378)          # diameter falls by 2 alpha sigma/viscosity per second
    if fluid != "oil": k = (m/m[i] < .35) & (m/m[i] > .03) & (A[:, 1]*1e3 > .02); r.update(lambda_fit=float(-1/3/np.polyfit(t[k]*tc, np.log(m[k]), 1)[0]) if k.sum() > 5 else None, lambda_measured=lm, t_end_over_lambda=t[-1]*tc/lZ)
    r["compare"] = [[a, b, float(np.interp(a, t, m)/m[i]) if a < t[-1] else None, float(np.interp(a, t, m)*2e3/D) if a < t[-1] else None] for a, b in C]; r["t"], r["mid"], r["low"] = t.tolist(), (2e3*m).tolist(), (2e3*A[:, 1]).tolist(); json.dump(r, open(f"compare_{tag}.json", "w")); print({k: v for k, v in r.items() if k not in ("compare", "t", "mid", "low")}); [print("  t/tc %g measured %.3f ours %s" % (a, b, c and round(c, 3))) for a, b, c, _ in r["compare"]]; return A
for q in sys.argv[1:]: A = read(*q.split(":"))
