"""Drop of radius 1 in another liquid, both conduct a little (leaky dielectrics), in a uniform electric field along z. Charges gather on the surface, the field pulls at them and both liquids start to turn.
Exact for a round drop and slow flow: Taylor (1966). Ratios drop/outside: R conductivity, S permittivity, M viscosity. Units: radius, outer field E0, outer permittivity, outer viscosity -> speed eps E0^2 a/mu.
Flow at the surface: u_theta = V sin 2 theta,  V = -9/10 (R-S)/((2+R)^2 (1+M)).  Deformation D = (length-width)/(length+width) = 9/16 F Ca/(2+R)^2,  F = R^2+1-2S+3/5 (R-S)(2+3M)/(1+M)
Ca = eps E0^2 a/tension.  F > 0: the drop gets longer along the field, F < 0: flat."""
import json
import numpy as np
CASES = dict(flat=(.1, 2., 1.), long=(10., 2., 1.), silicone=(.04, 1.4, .07))          # R, S, M
BOX = 14.                                                 # radius of the calculated region
def surface(R, S, M): return -.9*(R-S)/((2+R)**2*(1+M))
def shape(R, S, M): return 9/16*(R*R+1-2*S+.6*(R-S)*(2+3*M)/(1+M))/(2+R)**2          # D/Ca
def potential(R, r, z): d = np.hypot(r, z); i = d <= 1+1e-9; return np.where(i, -3/(2+R)*z, -z+(R-1)/(R+2)*z/np.where(i, 1, d)**3)
def flow(R, S, M, r, z):
    """speeds along r and z everywhere. t: angle from the axis; along the surface V sin 2t"""
    V = surface(R, S, M); d = np.maximum(np.hypot(r, z), 1e-12); st, ct = r/d, z/d; i = d <= 1; P2 = (3*ct**2-1)/2
    ur = 2*V*P2*np.where(i, d-d**3, d**-4.-d**-2.); ut = 2*V*ct*st*np.where(i, (5*d**3-3*d)/2, d**-4.); return ur*st+ut*ct, ur*ct-ut*st
def deform(pull2):
    """D/Ca from the P2(cos t) part of the outward pull of field and liquids: tension holds against it with 4 s for the shape r = 1 + s P2; D = 3/4 s"""
    return .75*pull2/4
def judge(c, x, u, t, us, pull, inner, unknowns, wall):
    """x, u: points and speeds in the liquids; t, us, pull: angles on the surface, speed along it, P2 part of the outward pull; inner: field inside"""
    near = np.hypot(*x.T) < 3; e = np.stack(flow(*c, *x[near].T), 1); D = deform(pull); m = lambda a: float(np.abs(a).max())
    return dict(R=c[0], S=c[1], M=c[2], speed=float(us[np.argmax(np.abs(us))]), speed_exact=surface(*c), shape=float(D), shape_exact=shape(*c), field=float(inner), field_exact=3/(2+c[0]), flow_error=m(np.hypot(*(u[near]-e).T))/m(np.hypot(*e.T)), unknowns=int(unknowns), wall=wall)
def store(d): json.dump(d, open("drop.json", "w"), indent=1); [print("RESULT", k, {a: float(f"{b:.6g}") for a, b in v.items()}) for k, v in d.items()]
if __name__ == "__main__":
    for k, c in CASES.items():
        e = 1e-5; r, z = np.random.default_rng(1).uniform(.1, 1.3, (2, 40)); f = lambda r, z: flow(*c, r, z); div = (f(r+e, z)[0]-f(r-e, z)[0])/2/e+f(r, z)[0]/r+(f(r, z+e)[1]-f(r, z-e)[1])/2/e; print(k, "V", surface(*c), "D/Ca", shape(*c), "div", np.abs(div).max(), "points inside", int((np.hypot(r, z) < 1).sum()))
