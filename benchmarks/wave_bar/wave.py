"""A steel bar whose foot suddenly moves with a constant speed. Exact for a bar without sideways strain (Poisson's ratio 0): the push runs through the bar as a wave with the speed c = sqrt(stiffness / density).
The free end rests until the wave arrives, then moves twice as fast as the foot until the wave has gone down and up once more, then rests again."""
import json
import numpy as np
E, RHO, L, R, V = 2.1e11, 7800., 1., .05, 1.; C = np.sqrt(E/RHO); T = L/C; END = 3.4*T          # Pa, kg/m3, length, radius, speed of the foot
def exact(t): return 2*V*np.clip(np.asarray(t, float)-T, 0, 2*T)            # path of the free end up to 5 T
def judge(name, t, u, **kw):
    """t, u: path of the free end"""
    t, u = np.array(t), np.array(u); k = int(np.argmax(u > V*T)) if u.max() > V*T else len(u)-1; a = float(np.interp(V*T, u[k-1:k+1], t[k-1:k+1])); s = t > 3.1*T; d = dict(half=a*1e6, half_exact=1.5*T*1e6, speed=C*T/(a-.5*T), speed_exact=C, stop=float(u[s].mean()*1e3), stop_exact=4*V*T*1e3, error=float(np.abs(u-exact(t)).max()/(4*V*T)), t=t.tolist(), u=u.tolist(), **kw)
    print("RESULT", name, {q: v for q, v in d.items() if not isinstance(v, list)}); json.dump(d, open(name+".json", "w"))
