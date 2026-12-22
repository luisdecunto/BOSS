"""Foam drainage equation, liquid content a at depth x: da/dt + d/dx( a^2 - sqrt(a)/2 da/dx ) = 0. Two exact solutions."""
import numpy as np
V, X0, L1, TEND = 1., 3., 20., 12.                           # speed of the wet front, where it starts, length of the column, end time
def front(x, t): s = np.minimum(np.asarray(x)-X0-V*t, 0.); return V*np.tanh(np.sqrt(V)*s)**2          # wet front that moves down into dry foam
L2, AC = 6., 1.                                              # column that stands on its liquid (content AC at the bottom), no flow through the top
def rest(x): return 1/(1/np.sqrt(AC)+(L2-np.asarray(x)))**2                                            # gravity in balance with suction
def errors(x1, a1, x2, a2):
    o = np.argsort(x1); x, a = np.asarray(x1)[o], np.asarray(a1)[o]; i = int(np.argmax(a < V/2)); pos = x[i-1]+(a[i-1]-V/2)/(a[i-1]-a[i])*(x[i]-x[i-1]); ex = X0+V*TEND-np.arctanh(np.sqrt(.5))/np.sqrt(V)
    o = np.argsort(x2); y, b = np.asarray(x2)[o], np.asarray(a2)[o]; tz = lambda f, s: float((np.diff(s)*(f[1:]+f[:-1])/2).sum())
    return dict(front_error=float((pos-X0)/(ex-X0)-1), front_profile_error=float(np.abs(a-front(x, TEND)).max()/V), lowest=float(a.min()), rest_profile_error=float(np.abs(b/rest(y)-1).max()), rest_liquid_error=tz(b, y)/tz(rest(y), y)-1, x1=x.tolist(), a1=a.tolist(), x2=y.tolist(), a2=b.tolist())
