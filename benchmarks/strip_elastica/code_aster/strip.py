"""code_aster, shell with large rotation: a flat strip bent by an end force that keeps its direction. Reference: the exact elastica (inextensible strip), solved here."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import math, numpy as np
from scipy.integrate import solve_bvp
E, L, h = 1.2e6, 10., .1; P = 4.; m0 = groups(mesh("strip"+N), "W", "E", "P10"); m = CREA_MAILLAGE(MAILLAGE=m0, MODI_MAILLE=_F(TOUT="OUI", OPTION="QUAD8_9")); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="COQUE_3D"))
ca = AFFE_CARA_ELEM(MODELE=mo, COQUE=_F(GROUP_MA="BODY", EPAIS=h, COQUE_NCOU=1)); mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=0.)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat)); fix = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=_F(GROUP_NO="W", DX=0., DY=0., DZ=0., DRX=0., DRY=0., DRZ=0.)); mom = AFFE_CHAR_MECA(MODELE=mo, FORCE_ARETE=_F(GROUP_MA="E", FZ=P))
ramp = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., 1.)); li = DEFI_LIST_REEL(DEBUT=0., INTERVALLE=_F(JUSQU_A=1., NOMBRE=20)); inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=li), ECHEC=_F(ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=2, SUBD_NIVEAU=4))
r = STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, EXCIT=(_F(CHARGE=fix), _F(CHARGE=mom, FONC_MULT=ramp)), COMPORTEMENT=_F(RELATION="ELAS", DEFORMATION="GROT_GDEP"), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-6, ITER_GLOB_MAXI=30))
v, t = at(r, "P10", ("DX", "DZ")); EI = E*h**3/12
def tip(p): q = solve_bvp(lambda s, y: np.vstack([y[1], -p*np.cos(y[0])/EI, np.cos(y[0]), np.sin(y[0])]), lambda a, b: np.array([a[0], b[1], a[2], a[3]]), np.linspace(0, L, 101), np.vstack([np.linspace(0, min(1.2, p/3), 101), np.zeros(101), np.linspace(0, L, 101), np.zeros(101)]), tol=1e-8, max_nodes=20000); return q.y[2, -1]-L, q.y[3, -1]
ex = [tip(P*a) if a > 0 else (0., 0.) for a in t]; err = max(math.hypot(a-c, b-d) for a, b, (c, d) in zip(v["DX"], v["DZ"], ex))/L
F = [r.getField("DEPL", i).getValuesWithDescription(["DX", "DZ"]) for i in r.getIndexes()]; json.dump(dict(xyz=list(m.getCoordinates().getValues()), node=list(F[0][1][0]), cmp=list(F[0][1][1]), val=[list(a[0]) for a in F], t=list(t), EI=EI, P=P), open(f"{HERE}/fields_strip.json", "w"))
save("strip_"+N, tip=(v["DX"][-1], v["DZ"][-1]), exact=ex[-1], tip_dx=v["DX"][-1], tip_dz=v["DZ"][-1], exact_dx=ex[-1][0], exact_dz=ex[-1][1], max_error_over_length=err, t=t, dx=v["DX"], dz=v["DZ"], ex=ex); CA.close()
