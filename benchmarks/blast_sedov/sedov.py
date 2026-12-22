"""Exact blast wave of a point explosion in a cold gas (Sedov, Taylor). Own solution: the similarity equations are integrated from the shock to the centre."""
import numpy as np
from scipy.integrate import solve_ivp
class Blast:
    def __init__(s, dim, gamma=1.4, energy=1., rho0=1.):
        s.d, s.g, s.r0 = dim, gamma, rho0; g, d = gamma, dim
        def f(x, y):                                        # y = speed, density, pressure behind the shock, scaled with shock speed and outer density; x = r / shock radius
            u, G, p = y; a = u-x; k = (d-1)*u/x; du = (d*p-g*p*k-d/2*u*a*G)/(g*p-G*a*a); return [du, -G*(du+k)/a, G*(d/2*u-a*du)]
        s.sol = solve_ivp(f, (1, 1e-3), [2/(g+1), (g+1)/(g-1), 2/(g+1)], method="DOP853", rtol=1e-10, atol=1e-13, dense_output=True); x = np.linspace(1e-3, 1, 100001); u, G, p = s.sol.sol(x); w = (G*u*u/2+p/(g-1))*x**(d-1); I = ((w[1:]+w[:-1])/2*np.diff(x)).sum()+p[0]/(g-1)*1e-3**d/d; s.alpha = {1: 2, 2: 2*np.pi, 3: 4*np.pi}[d]*(2/(d+2))**2*I; s.E = energy
    def radius(s, t): return (s.E*t*t/s.alpha/s.r0)**(1/(s.d+2))
    def __call__(s, r, t): R = s.radius(t); V = 2/(s.d+2)*R/t; x = np.asarray(r)/R; u, G, p = s.sol.sol(np.clip(x, 1e-3, 1)); o = x > 1; return np.where(o, 0, u*V), np.where(o, s.r0, G*s.r0), np.where(o, 0, p*s.r0*V*V)          # speed, density, pressure
if __name__ == "__main__": [print(d, "alpha", Blast(d).alpha, "shock radius at 0.8:", Blast(d).radius(.8)) for d in (2, 3)]
