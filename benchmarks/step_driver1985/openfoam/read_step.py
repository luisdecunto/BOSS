"""Point where the flow attaches again behind the step: friction on the floor changes sign. python read_step.py DIR ...      writes step.json"""
import json, os, re, sys
import numpy as np
def patch(p, name="lowerWall"):
    s = open(p).read(); s = s[s.index("boundaryField"):]; s = s[re.search(r"\n\s+"+name+r"\s*\n", s).start():]; return np.array(re.search(r"nonuniform List<\w+>\s*\d+\s*\(\n(.*?)\n\)\s*;", s, re.S)[1].replace("(", "").replace(")", "").split(), float)
out, h, U0 = {}, .0127, 44.2
for d in sys.argv[1:]:
    T = sorted((a for a in os.listdir(d) if re.fullmatch(r"\d+", a) and a != "0"), key=int); r = []
    for t in T[-2:]:
        x = patch(f"{d}/{t}/Cx")/h; tau = -patch(f"{d}/{t}/wallShearStress").reshape(-1, 3)[:, 0]; o = np.argsort(x); x, tau = x[o], tau[o]; r.append(max(x[i]-tau[i]*(x[i+1]-x[i])/(tau[i+1]-tau[i]) for i in range(len(x)-1) if tau[i] < 0 < tau[i+1] and x[i] > 0))
    out[d] = dict(steps=int(T[-1]), reattachment=float(r[-1]), change_last_500=float(r[-1]-r[0]), measured=6.26, error=float(r[-1]/6.26-1), x=x.tolist(), friction=(tau/(.5*U0**2)).tolist()); print("RESULT", d, {k: v for k, v in out[d].items() if not isinstance(v, list)})
json.dump(out, open("step.json", "w"))
