"""Ideal plastic steel (von Mises, no hardening) as plain functions on arrays: strain in, stress and exact tangent out. For FEniCSx cases that keep the plastic strain at the integration points."""
import numpy as np
def plane_stress(e, ep, E, nu, sy):
    """e, ep: total and plastic strain (n, 3) as xx, yy, 2xy. Returns stress, tangent, new plastic strain (Simo and Taylor's projection onto plane stress)."""
    n = len(e); C = E/(1-nu**2)*np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]]); P = np.array([[2, -1, 0], [-1, 2, 0], [0, 0, 6]])/3; G = E/2/(1+nu); s = (e-ep)@C; a, b = (s[:, 0]+s[:, 1])**2/6, (s[:, 1]-s[:, 0])**2/2+2*s[:, 2]**2; f = lambda g: a/2/(1+E*g/3/(1-nu))**2+b/2/(1+2*G*g)**2-sy**2/3
    D = np.broadcast_to(C, (n, 3, 3)).copy(); pl = f(0.) > 1e-12*sy**2; g = np.zeros(n)
    if pl.any():
        a_, b_, x = a[pl], b[pl], np.zeros(pl.sum()); k1, k2 = E/3/(1-nu), 2*G
        for _ in range(60): u, v = 1+k1*x, 1+k2*x; F = a_/2/u**2+b_/2/v**2-sy**2/3; dx = F/(a_*k1/u**3+b_*k2/v**3); x = x+dx; done = np.abs(dx).max()*E < 1e-13; 
        g[pl] = x; X = np.linalg.inv(np.linalg.inv(C)[None]+x[:, None, None]*P[None]); t = np.einsum("nij,jk,nk->ni", X, np.linalg.inv(C), s[pl]); s[pl] = t; ep = ep.copy(); ep[pl] += x[:, None]*(t@P); m = np.einsum("nij,nj->ni", X, t@P); D[pl] = X-m[:, :, None]*m[:, None, :]/np.einsum("ni,ni->n", t@P, m)[:, None, None]
    return s, D, ep
def solid(e, ep, E, nu, sy):
    """e, ep: total and plastic strain (n, 4) as rr, tt, zz, 2rz (or xx, yy, zz, 2xy). Radial return for a full 3D stress state."""
    K, G = E/3/(1-2*nu), E/2/(1+nu); one = np.array([1., 1, 1, 0]); w = np.array([1., 1, 1, .5]); I = np.diag(w)-np.outer(one, one)/3; el = e-ep; d = el*w-(el[:, :3].sum(1)/3)[:, None]*one; st = 2*G*d; q = np.sqrt(1.5*((st[:, :3]**2).sum(1)+2*st[:, 3]**2)); pl = q > sy*(1+1e-12); r = np.where(pl, sy/np.maximum(q, 1e-30), 1.); s = K*el[:, :3].sum(1)[:, None]*one+r[:, None]*st; D = np.broadcast_to(K*np.outer(one, one), (len(e), 4, 4))+2*G*r[:, None, None]*I; D = D.copy(); D[pl] -= (2*G*r[pl]*1.5/q[pl]**2)[:, None, None]*st[pl][:, :, None]*st[pl][:, None, :]; return s, D, ep+((1-r)[:, None]*d)*np.array([1., 1, 1, 2])
