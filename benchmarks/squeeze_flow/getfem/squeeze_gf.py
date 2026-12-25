"""GetFEM: the same slow flow with triangles of second order for the speeds and first order for the pressure. python squeeze_gf.py [N]"""
import sys
import getfem as gf
from squeeze import *
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10; gf.util_trace_level(0) if hasattr(gf, "util_trace_level") else None; store = {}; size = [0]
def model(b, pure=False):          # one mesh for every grading
    if (b, pure) not in store:
        xi = np.linspace(0, 1, 4*N+1); m = gf.Mesh("regular simplices", 1-((1+b)**(1-xi)-1)/b, np.linspace(0, 1, N+1)); P = m.pts(); [m.set_region(i, m.faces_from_pid(np.where(np.isclose(P[c], v))[0])) for i, c, v in ((1, 0, 0), (2, 1, 0), (3, 1, 1))]; fu, fp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); fu.set_classical_fem(2); fp.set_classical_fem(1); im = gf.MeshIm(m, gf.Integ("IM_TRIANGLE(7)")); M = gf.Model("real"); M.add_fem_variable("u", fu); M.add_fem_variable("p", fp)
        for q in ("a", "nn", "cut", "eps"): M.add_initialized_data(q, [1.])
        M.add_initialized_data("top", [0., -1.]); M.add_initialized_data("H1", [[1., 0.], [0., 0.]]); M.add_initialized_data("H2", [[0., 0.], [0., 1.]]); M.add_initialized_data("zero", [0., 0.]); D = lambda u: (f"Grad_{u}(1,1)", f"{u}(1)/X(1)", f"a*Grad_{u}(2,2)", f"(a*Grad_{u}(1,2)+Grad_{u}(2,1))/2"); d, e = D("u"), D("Test_u"); r2 = f"(2*(sqr({d[0]})+sqr({d[1]})+sqr({d[2]})+2*sqr({d[3]}))+sqr(eps))"; mu = f"pow({r2}/sqr(cut),(nn-1)/2)" if pure else f"min(1,pow({r2}/sqr(cut),(nn-1)/2))"
        M.add_nonlinear_term(im, f"X(1)*(2*{mu}*(({d[0]})*({e[0]})+({d[1]})*({e[1]})+({d[2]})*({e[2]})+2*({d[3]})*({e[3]}))-p*({e[0]}+{e[1]}+{e[2]})-Test_p*({d[0]}+{d[1]}+{d[2]}))"); M.add_generalized_Dirichlet_condition_with_multipliers(im, "u", fu, 1, "zero", "H1"); M.add_generalized_Dirichlet_condition_with_multipliers(im, "u", fu, 2, "zero", "H2"); M.add_Dirichlet_condition_with_multipliers(im, "u", fu, 3, "top"); store[b, pure] = M, im, f"X(1)*{mu}*{r2}"; size[0] = fu.nbdof()+fp.nbdof()
    return store[b, pure]
def force(f, R, H, Wp):
    a = 2*R/H; s = Wp/2/R; M, im, power = model(round(min(a, 60.), 6), f.get('pure', False)); [M.set_variable(q, [v]) for q, v in (("a", a), ("nn", f["n"]), ("cut", f["cut"]/s), ("eps", 1e-6*a))]; M.solve("max_res", 1e-9*a*a, "max_iter", 80, "lsolver", "mumps"); return float(gf.asm_generic(im, 0, power, -1, M))*2*np.pi*(H/2/R)*2*f["k"]*(s*R)*R/2
model(60.); run(force, N, size[0])
