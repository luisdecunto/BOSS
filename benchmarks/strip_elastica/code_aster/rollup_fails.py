"""code_aster, shell with very large rotation: a flat strip bent into a full circle by an end moment. Exact: M = 2 pi E I / L closes the circle."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import math
E, L, h = 1.2e6, 10., .1; M = 2*math.pi*E*h**3/12/L; m0 = groups(mesh("strip"+N), "W", "E", "P10"); m = CREA_MAILLAGE(MAILLAGE=m0, MODI_MAILLE=_F(TOUT="OUI", OPTION="QUAD8_9")); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="COQUE_3D"))
ca = AFFE_CARA_ELEM(MODELE=mo, COQUE=_F(GROUP_MA="BODY", EPAIS=h, COQUE_NCOU=1)); mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=0.)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat)); fix = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=_F(GROUP_NO="W", DX=0., DY=0., DZ=0., DRX=0., DRY=0., DRZ=0.)); mom = AFFE_CHAR_MECA(MODELE=mo, FORCE_ARETE=_F(GROUP_MA="E", MY=-M))
ramp = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., 1.)); li = DEFI_LIST_REEL(DEBUT=0., INTERVALLE=_F(JUSQU_A=1., NOMBRE=40)); inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=li), ECHEC=_F(ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=2, SUBD_NIVEAU=4))
r = STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, EXCIT=(_F(CHARGE=fix), _F(CHARGE=mom, FONC_MULT=ramp)), COMPORTEMENT=_F(RELATION="ELAS", DEFORMATION="GROT_GDEP"), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-6, ITER_GLOB_MAXI=30))
v, t = at(r, "P10", ("DX", "DZ")); ex = [(L*(math.sin(2*math.pi*s)/(2*math.pi*s)-1), L*(1-math.cos(2*math.pi*s))/(2*math.pi*s)) if s > 0 else (0., 0.) for s in t]; err = max(math.hypot(a-c, abs(b)-d) for a, b, (c, d) in zip(v["DX"], v["DZ"], ex))/L
save("rollup_"+N, tip_gap=math.hypot(v["DX"][-1]+L, v["DZ"][-1])/L, max_error=err, steps=len(t), t=t, dx=v["DX"], dz=v["DZ"]); CA.close()
