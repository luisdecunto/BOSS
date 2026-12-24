"""code_aster, buckling of a simply supported square plate pressed from two sides. Exact (Kirchhoff): 4 pi^2 D / b^2 per unit width."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import math
E, nu, h = 2.1e11, .3, .01; m = groups(mesh("plate"+N), "W", "E", "S", "N", "P00"); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="DKT")); ca = AFFE_CARA_ELEM(MODELE=mo, COQUE=_F(GROUP_MA="BODY", EPAIS=h)); mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=nu)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat))
bc = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=(_F(GROUP_NO=("W", "E", "S", "N"), DZ=0.), _F(GROUP_NO="W", DX=0.), _F(GROUP_NO="P00", DY=0.), _F(TOUT="OUI", DRZ=0.))); ld = AFFE_CHAR_MECA(MODELE=mo, FORCE_ARETE=_F(GROUP_MA="E", FX=-1.))
r = MECA_STATIQUE(MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, EXCIT=(_F(CHARGE=bc), _F(CHARGE=ld))); sg = CREA_CHAMP(TYPE_CHAM="ELGA_SIEF_R", OPERATION="EXTR", RESULTAT=r, NOM_CHAM="SIEF_ELGA", NUME_ORDRE=1)
K = CALC_MATR_ELEM(OPTION="RIGI_MECA", MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, CHARGE=bc); G = CALC_MATR_ELEM(OPTION="RIGI_GEOM", MODELE=mo, CARA_ELEM=ca, SIEF_ELGA=sg); nd = NUME_DDL(MATR_RIGI=K); KA = ASSE_MATRICE(MATR_ELEM=K, NUME_DDL=nd); GA = ASSE_MATRICE(MATR_ELEM=G, NUME_DDL=nd)
md = CALC_MODES(MATR_RIGI=KA, MATR_RIGI_GEOM=GA, OPTION="PLUS_PETITE", TYPE_RESU="MODE_FLAMB", CALC_CHAR_CRIT=_F(NMAX_CHAR_CRIT=3)); c = [abs(a) for a in RECU_TABLE(CO=md, NOM_PARA="CHAR_CRIT").EXTR_TABLE().values()["CHAR_CRIT"]]; ex = 4*math.pi**2*E*h**3/12/(1-nu**2)
save("buckling_"+N, critical=min(c), exact=ex, error=min(c)/ex-1, all=c); CA.close()
