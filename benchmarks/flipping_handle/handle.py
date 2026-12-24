"""A T-shaped handle that floats and spins about its stem. This is the middle one of its three main axes, and spinning about it is unstable: the handle flips over, spins on, and flips back. Shared by the tools: the handle, the exact solution, the comparison.
The handle is made of 33 equal beads (mass 1, 0.1 apart): 21 in the bar along x, 12 in the stem along -y."""
import json, os, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk
BEADS = np.array([(.1*i, 0, 0) for i in range(-10, 11)]+[(0, -.1*i, 0) for i in range(1, 13)]); BEADS = BEADS-BEADS.mean(0); INERTIA = np.array([(BEADS[:, 1]**2).sum(), (BEADS[:, 0]**2).sum(), (BEADS**2).sum()])          # smallest, middle, largest
SPIN = np.array([.01, 1., 0.])*2*np.pi                       # one turn per second about the stem, and a hundredth of it about the bar
END, STEP = 40., float(os.environ.get("STEP", 5e-4)); OUT = .01
def exact():
    """time from flip to flip (elliptic integral, Landau and Lifshitz, Mechanics, section 37), and the angle by which the handle turns about the fixed axis meanwhile"""
    I, w = INERTIA, SPIN; E2, L2 = (I*w*w).sum(), (I*I*w*w).sum(); a, b, c = I if L2 > E2*I[1] else I[::-1]; rate = np.sqrt((c-b)*(L2-E2*a)/(a*b*c)); k2 = (b-a)*(E2*c-L2)/((c-b)*(L2-E2*a)); flip = 2*ellipk(k2)/rate; f = lambda t, w: np.array([(I[1]-I[2])*w[1]*w[2]/I[0], (I[2]-I[0])*w[2]*w[0]/I[1], (I[0]-I[1])*w[0]*w[1]/I[2]]); ev = lambda t, w: w[1]
    s = solve_ivp(f, (0, 2.2*flip), w, method="DOP853", rtol=1e-13, atol=1e-13, events=ev, dense_output=True); t0, t1 = s.t_events[0][:2]; assert abs(t1-t0-flip) < 1e-8*flip, (t1-t0, flip); t = np.linspace(t0, t1, 40001); q = s.sol(t); turn = np.sqrt(L2)*(I[0]*q[0]**2+I[1]*q[1]**2)/(I[0]**2*q[0]**2+I[1]**2*q[1]**2); h = t[1]-t[0]; return float(flip), float(h/3*(turn[0]+turn[-1]+4*turn[1:-1:2].sum()+2*turn[2:-1:2].sum())), float(t0)
def judge(t, R, wall):
    """R[i]: rotation from the handle to space at t[i]; its columns are the directions of bar, stem (upwards) and the third axis"""
    from scipy.interpolate import CubicSpline
    L = INERTIA*SPIN; n = L/np.linalg.norm(L); up = R[:, :, 1]@n; i = np.where(up[:-1]*up[1:] < 0)[0]; S = CubicSpline(t, up); z = np.array([r for r in S.roots(extrapolate=False)]); flip, turn, first = exact(); e = np.eye(3); p = e[0]-n*n[0]; p /= np.linalg.norm(p); q = np.cross(n, p); ang = np.unwrap(np.arctan2(R[:, :, 2]@q, R[:, :, 2]@p)); A = CubicSpline(t, ang)          # angle of the third axis about the fixed axis
    d = dict(flips=len(z), first=float(z[0]), first_exact=first, flip=float(np.diff(z).mean()), flip_exact=flip, turn=float(np.degrees(np.diff(A(z)).mean())), turn_exact=float(np.degrees(turn)), last=float(z[-1]), last_exact=float(first+flip*(len(z)-1)), wall=wall); j = slice(None, None, 4); json.dump(dict(d, t=t[j].round(4).tolist(), up=up[j].round(5).tolist()), open("handle.json", "w")); np.savez_compressed("fields.npz", t=t, R=R.astype("f4")); print("RESULT", d, flush=True)
if __name__ == "__main__": print(INERTIA, exact())
