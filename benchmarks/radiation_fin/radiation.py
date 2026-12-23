"""Cooling by heat radiation into empty space (0 K). Exact solutions and judging, shared by the tools; SI units, kelvin.
fin   thin aluminium plate, hot at its root, radiates from both faces; end insulated. Exact for a thin plate: k s T'' = 2 e S T**4, integrated once by hand.
ball  hot copper ball; conducts so well that it has one temperature: T**-3 grows evenly with time."""
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
S = 5.670374419e-8; KF, THICK, LONG, EF, ROOT = 200., 2e-3, .3, .9, 400.; KB, RC, RB, EB, HOT, END = 390., 3.45e6, .01, .8, 1000., 3000.
C = 2*EF*S/(KF*THICK); TIMES = np.linspace(0, END, 301)
def reach(tip, T):                                          # distance from the insulated end at which the fin has temperature T; T = tip + w**2 removes the singular end
    return quad(lambda w: 2/np.sqrt(.4*C*sum((tip+w*w)**i*tip**(4-i) for i in range(5))), 0, np.sqrt(T-tip))[0]
TIP = brentq(lambda a: reach(a, ROOT)-LONG, 50, ROOT-1e-6)
HEAT = KF*THICK*np.sqrt(.4*C*(ROOT**5-TIP**5))              # W per m of width
fin = lambda x: np.array([brentq(lambda T: reach(TIP, T)-(LONG-a), TIP, ROOT) if 0 < a < LONG else (ROOT if a <= 0 else TIP) for a in np.atleast_1d(x)])
ball = lambda t: (HOT**-3+9*EB*S/(RC*RB)*np.asarray(t, float))**(-1/3)
def judge(f, b, wall, unknowns):
    """f: x, T along the middle of the fin, heat into the root; b: t, T of the surface, T in the middle"""
    x, T = np.array(f["x"]), np.array(f["T"]); o = np.argsort(x); x, T = x[o], T[o]; e = fin(x); t = np.array(b["t"]); k = int(np.argmin(abs(t-600)))
    d = dict(heat=f["heat"], heat_exact=HEAT, tip=float(T[-1]), tip_exact=float(TIP), fin_error=float(np.max(np.abs(T/e-1))), efficiency=float(f["heat"]/(2*EF*S*ROOT**4*LONG)), ball_600=b["surface"][k], ball_600_exact=float(ball(t[k])), ball_error=float(np.max(np.abs(np.array(b["surface"])/ball(t)-1))), inside=float(np.max(np.array(b["middle"])-np.array(b["surface"]))), wall=wall, unknowns=unknowns)
    print("RESULT", d); json.dump(dict(d, fin=dict(x=x.tolist(), T=T.tolist()), ball={q: list(map(float, v)) for q, v in b.items()}), open("radiation.json", "w"), default=float)
