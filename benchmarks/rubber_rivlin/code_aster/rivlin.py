"""code_aster: blown-up shell and twisted cylinder of rubber, in 3D, law ELAS_HYPER. MESH=n2 KIND=shell MODEL=3D_SI run_aster rivlin.py      MODEL: 3D_SI (fewer integration points) or 3D"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
import numpy as np
from rubber import *
pre, kind, model = os.environ["MESH"], os.environ["KIND"], os.environ.get("MODEL", "3D_SI"); shell = kind == "shell"; hold = ("INNER",) if shell else ("BOT", "TOP"); m = groups(mesh(f"{pre}_{kind}"), *(hold+(("X0", "Y0", "Z0") if shell else ()))); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3)
mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION=model)); mat = DEFI_MATERIAU(ELAS_HYPER=_F(C10=C1, C01=C2, C20=0., K=K, RHO=0.)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat)); steps = STEPS_SHELL if shell else STEPS_CYL
par = ("X", "Y", "Z", "INST"); g = (lambda i: FORMULE(NOM_PARA=par, VALE=f"(INST*{LMAX-1})*{'XYZ'[i]}")) if shell else (lambda i: FORMULE(NOM_PARA=par, VALE=("cos(INST*%g*Z)*X-sin(INST*%g*Z)*Y-X" % (TWIST, TWIST), "sin(INST*%g*Z)*X+cos(INST*%g*Z)*Y-Y" % (TWIST, TWIST), "0.*Z")[i]))
main = AFFE_CHAR_CINE_F(MODELE=mo, MECA_IMPO=_F(GROUP_NO=hold, DX=g(0), DY=g(1), DZ=g(2))); ch = [_F(CHARGE=main)]
if shell:                                                    # planes of symmetry, without the nodes that are already held
    inner = set(m.getNodes("INNER"))
    for a, c in (("X0", "DX"), ("Y0", "DY"), ("Z0", "DZ")): m.setGroupOfNodes("F"+a, [n for n in m.getNodes(a) if n not in inner])
    ch.append(_F(CHARGE=AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=(_F(GROUP_NO="FX0", DX=0.), _F(GROUP_NO="FY0", DY=0.), _F(GROUP_NO="FZ0", DZ=0.)))))
inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=DEFI_LIST_REEL(VALE=tuple(np.linspace(0, 1, NS+1)))), ECHEC=_F(EVENEMENT="ERREUR", ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=4, SUBD_NIVEAU=3)); r = None
try: r = STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=tuple(ch), COMPORTEMENT=_F(RELATION="ELAS_HYPER", DEFORMATION="GREEN_LAGRANGE", TOUT="OUI"), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-7, ITER_GLOB_MAXI=30), SOLVEUR=_F(METHODE="MUMPS"))
except CA.AsterError as e: print("STOPPED", str(e)[:150]); r = globals().get("r")
out, T = [], []
if r is not None and len(r.getIndexes()) > 1:
    r = CALC_CHAMP(reuse=r, RESULTAT=r, FORCE="REAC_NODA"); h = "INNER" if shell else "TOP"
    for i in r.getIndexes():
        t = r.getTime(i)
        if t < 1e-9 or abs(t*NS-round(t*NS)) > 1e-6: continue
        def vec(f): v = r.getField(f, i).getValuesWithDescription(["DX", "DY", "DZ"], [h]); a = np.zeros_like(X); n, c = np.array(v[1][0]), np.array(v[1][1]); [a.__setitem__((n[c == q], k), np.array(v[0])[c == q]) for k, q in enumerate(("DX", "DY", "DZ"))]; return a
        k = np.array(m.getNodes(h)); f, y = vec("REAC_NODA")[k], (X+vec("DEPL"))[k]; s = 1+t*(LMAX-1) if shell else t*TWIST; T.append(s); out.append(float((f*y/np.linalg.norm(y, axis=1)[:, None]).sum()/(np.pi/2*s**2)) if shell else (float((y[:, 0]*f[:, 1]-y[:, 1]*f[:, 0]).sum()), float(f[:, 2].sum())))
d = dict(element="HEXA20 "+model, unknowns=3*len(X), completed=len(out) == NS, steps=T)
if shell and out: ex = [shell_pressure(s) for s in T]; d.update(pressure=out, exact=ex, error=out[-1]/ex[-1]-1)
elif out: ex = [(torque(s), end_force(s)) for s in T]; d.update(torque=[o[0] for o in out], force=[o[1] for o in out], torque_error=out[-1][0]/ex[-1][0]-1, force_error=out[-1][1]/ex[-1][1]-1)
save(f"rivlin_{pre}_{kind}_{model}", **d); CA.close()
