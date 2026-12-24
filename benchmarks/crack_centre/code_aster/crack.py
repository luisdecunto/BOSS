"""code_aster, plate with a centre crack (half length 0.5 of the half width), plane strain. Reference stress intensity: Tada's formula (0.1 %)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import math
E, nu, s = 2.1e11, .3, 1e8; m = groups(mail("crack"+N), "W", "LIG", "LIP", "N"); m = DEFI_GROUP(reuse=m, MAILLAGE=m, CREA_GROUP_NO=_F(NOM="TIP", INTERSEC=("LIP", "LIG"))); m = MODI_MAILLAGE(reuse=m, MAILLAGE=m, ORIE_PEAU=_F(GROUP_MA_PEAU=("LIP", "N"))); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="D_PLAN")); mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=nu)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat))
bc = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=(_F(GROUP_NO="W", DX=0.), _F(GROUP_NO="LIG", DY=0.)), PRES_REP=_F(GROUP_MA="N", PRES=-s)); r = MECA_STATIQUE(MODELE=mo, CHAM_MATER=cm, EXCIT=_F(CHARGE=bc)); f = DEFI_FOND_FISS(MAILLAGE=m, SYME="OUI", FOND_FISS=_F(GROUP_NO="TIP"), LEVRE_SUP=_F(GROUP_MA="LIP"))
g = CALC_G(RESULTAT=r, OPTION=("G", "K"), THETA=_F(FISSURE=f, R_INF=.05, R_SUP=.2)).EXTR_TABLE().values(); a = .5; K = s*math.sqrt(math.pi*a)*(1-.025*a**2+.06*a**4)/math.sqrt(math.cos(math.pi*a/2)); KG = math.sqrt(E*g["G"][0]/(1-nu**2))
r = CALC_CHAMP(reuse=r, RESULTAT=r, CONTRAINTE="SIGM_NOEU"); S_, D_ = r.getField("SIGM_NOEU", 1).getValuesWithDescription(["SIYY"]), r.getField("DEPL", 1).getValuesWithDescription(["DX", "DY"]); json.dump(dict(node=list(S_[1][0]), s=list(S_[0]), dnode=list(D_[1][0]), cmp=list(D_[1][1]), d=list(D_[0])), open(f"{HERE}/fields_crack.json", "w"))
save("crack_"+N, K_from_energy=KG, K_direct=g["K1"][0], K_reference=K, error=KG/K-1); CA.close()
