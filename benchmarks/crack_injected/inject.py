"""Liquid injected into an elastic solid opens a disc-shaped crack. Thin film of liquid (lubrication) + elastic solid + growth when the stress intensity reaches the toughness.
Lengths along the crack are divided by its radius R(t), so the mesh moves with the tip. The solid enters through two results of a finite element tool for a crack of radius 1 and E' = 1:
C (opening at the nodes for a unit pressure at each node) and k (stress intensity for the same pressures).
E' = E/(1-nu^2). Exact limits: no viscosity R = (3 E' V/(8 sqrt(pi) K))^(2/5); no toughness R = 0.6955 (E' Q^3 t^4/(12 mu))^(1/9) (Savitski and Detournay 2002)."""
import numpy as np
def tough(Ep, K, V): return (3*Ep*V/(8*np.sqrt(np.pi)*K))**.4
def viscous(Ep, mu, Q, t): return .6955*(Ep*Q**3*t**4/12/mu)**(1/9)
def leaky(Q, Cp, t): return np.sqrt(2)/np.pi*(Q*Q*t/Cp**2)**.25          # all the liquid leaks into the pores: rate Cp/sqrt(time since the crack arrived) through both faces
def exact_opening(x): return 8/np.pi*np.sqrt(np.maximum(1-x*x, 0))                    # uniform pressure 1, both faces, E' = 1, R = 1 (Sneddon 1946)
def intensity(x, C):
    """Stress intensity for a unit pressure at each node, from the energy released when the crack grows: K^2 = integral of (3/2 p + x dp/dx) w x dx. This is a product k k^T in the pressures, so k is its only eigenvector."""
    n = len(x); gp, gw = np.polynomial.legendre.leggauss(4); h = np.diff(x); X = (x[:-1, None]+x[1:, None])/2+h[:, None]/2*gp; W = h[:, None]/2*gw; N = np.stack([(1-gp)/2, (1+gp)/2]); B = np.array([-1., 1.])/h[:, None]; M = np.zeros((n, n)); i = np.arange(n-1)
    for a in (0, 1):
        for b in (0, 1): np.add.at(M, (i+a, i+b), ((1.5*N[a]+X*B[:, a:a+1])*N[b]*X*W).sum(1))
    S = M@C; S = (S+S.T)/2; val, vec = np.linalg.eigh(S); k = vec[:, -1]*np.sqrt(val[-1]); return k*np.sign(k.sum())
def grow(x, C, k, Ep, mu, K, Q, V0, tend, t0=None, R0=None, per_decade=60, volume=None, Cp=0.):
    """x: nodes from the centre (0) to the tip (1). Injection at rate Q until the volume is V0, then nothing (or volume(t), if given). Returns t, R, opening in the centre, pressure in the centre."""
    n = len(x); gp, gw = np.polynomial.legendre.leggauss(3); h = np.diff(x); X = (x[:-1, None]+x[1:, None])/2+h[:, None]/2*gp; Wq = h[:, None]/2*gw*X; N = np.stack([(1-gp)/2, (1+gp)/2]); B = np.array([-1., 1.])/h[:, None]          # linear functions on every piece
    vol = np.zeros(n); [np.add.at(vol, np.arange(n-1)+a, (Wq*N[a]).sum(1)) for a in (0, 1)]; ts = V0/Q
    t0 = t0 or 1e-6*ts; R = R0 or tough(Ep, K, Q*t0);          # start: a small crack just about to grow
    p = np.full(n, 1.)*Q*t0/(2*np.pi*R**3/Ep*(vol@C.sum(1))); T, Rs, ws, ps, full = [t0], [R], [], [], []; w = R/Ep*(C@p); ws.append(w[0]); ps.append(p[0]); full.append(w); t = t0
    grid = np.unique(np.r_[np.geomspace(t0, ts, int(per_decade*np.log10(ts/t0))+1), ts+np.geomspace(1e-3*ts, max(tend-ts, 2e-3*ts), int(per_decade*2.5))]) if tend > ts else np.geomspace(t0, tend, int(per_decade*np.log10(tend/t0))+1)
    def residual(p, R, wo, Ro, dt, q):                         # volume balance of every node; mesh moves with speed x dR/dt
        w = R/Ep*(C@p); wg, dp = w[:-1, None]*N[0]+w[1:, None]*N[1], (B[:, 0]*p[:-1]+B[:, 1]*p[1:]); og = wo[:-1, None]*N[0]+wo[1:, None]*N[1]; v = X*(R-Ro)/dt; m3 = np.maximum(wg, 0)**3/12/mu; F = np.zeros(n)
        for a in (0, 1): np.add.at(F, np.arange(n-1)+a, ((R*R*wg-Ro*Ro*og)/dt*N[a]*Wq).sum(1)+((m3*dp[:, None]/R+wg*v)*Wq).sum(1)*B[:, a]*R)
        if Cp:                                                # leakage during this step; t0_: when the tip passed this place
            rr = X*R; t0_ = np.where(rr <= Ro, np.interp(rr, hist[1], hist[0]), now+dt*np.clip((rr-Ro)/max(R-Ro, 1e-300), 0, 1)); s_ = 2*Cp*(np.sqrt(np.maximum(now+dt-t0_, 0))-np.sqrt(np.maximum(now-t0_, 0)))/dt; [np.add.at(F, np.arange(n-1)+a, (s_*N[a]*Wq).sum(1)*R*R) for a in (0, 1)]
        F[0] -= q/2/np.pi; return F, w
    def jac(p, R, wo, Ro, dt, q):
        w = R/Ep*(C@p); wg, dp = w[:-1, None]*N[0]+w[1:, None]*N[1], B[:, 0]*p[:-1]+B[:, 1]*p[1:]; v = X*(R-Ro)/dt; Jw, Jp = np.zeros((n, n)), np.zeros((n, n)); i = np.arange(n-1); m3, m2 = np.maximum(wg, 0)**3/12/mu, np.maximum(wg, 0)**2/4/mu
        for a in (0, 1):
            for b in (0, 1): np.add.at(Jw, (i+a, i+b), (R*R/dt*N[a]*N[b]*Wq).sum(1)+((m2*dp[:, None]/R+v)*N[b]*Wq).sum(1)*B[:, a]*R); np.add.at(Jp, (i+a, i+b), (m3*Wq).sum(1)*B[:, a]*B[:, b])
        return Jw@C*R/Ep+Jp
    def step(p, R, wo, dt, t, q, mode):                       # one implicit step; None if Newton does not get there
        Ro, scale = R, Q/2/np.pi; p_, R_ = p.copy(), R
        for it in range(60):
            F, w_ = residual(p_, R_, wo, Ro, dt, q)
            if mode == "grow": F = np.r_[F, (np.sqrt(R_)*(k@p_)-K)/K*scale]
            if not np.isfinite(F).all(): return None
            if it and np.abs(F).max() < 1e-7*scale: return p_, R_, w_
            J = jac(p_, R_, wo, Ro, dt, q)
            if mode == "grow": e = 1e-6*R_; J = np.block([[J, ((residual(p_, R_+e, wo, Ro, dt, q)[0]-F[:-1])/e)[:, None]], [(np.sqrt(R_)*k/K*scale)[None], np.array([[.5/np.sqrt(R_)*(k@p_)/K*scale]])]])
            try: d = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError: return None
            a = 1.
            if mode == "grow" and abs(d[-1]) > .1*R_: a = .1*R_/abs(d[-1])
            wn = R_/Ep*(C@(p_+a*d[:n])); low = wn[:-1] < .1*w_[:-1]                                       # the crack must stay open
            if low.any(): a *= max(.05, float(np.min(.9*w_[:-1][low]/np.maximum(w_[:-1][low]-wn[:-1][low], 1e-300))))
            p_ = p_+a*d[:n]; R_ = R_+(a*d[-1] if mode == "grow" else 0.)
        return None
    now, hist = t, ([t0, t0], [0, R])
    for tn in grid[1:]:
        q = Q if tn <= ts*(1+1e-9) else 0.; dt = tn-t
        while t < tn*(1-1e-12):
            dt = min(dt, tn-t); q = (volume(t+dt)-volume(t))/dt if volume else q; z = step(p, R, w, dt, t, q, "fixed")
            if z is None or np.sqrt(z[1])*(k@z[0]) > K*(1+1e-9): z = step(p, R, w, dt, t, q, "grow")
            if z is None or z[1] < R*(1-1e-9):
                dt /= 3
                if dt < 1e-9*tn: raise RuntimeError(f"no convergence at t = {tn:.4g}")
                continue
            p, R, w = z; t += dt; dt *= 2; now = t; hist[0].append(t); hist[1].append(max(R, hist[1][-1]*(1+1e-12)))
        T.append(t); Rs.append(R); ws.append(w[0]); ps.append(p[0]); full.append(w)
    return dict(t=T, R=Rs, w0=ws, p0=ps, w=w.tolist(), p=p.tolist(), x=x.tolist(), all=full, leaked=float(1-2*np.pi*R*R*(vol@w)/(Q*t)), volume_error=float(2*np.pi*R*R*(vol@w)/(volume(t) if volume else min(V0, Q*t))-1))
