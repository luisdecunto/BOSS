"""code_aster: beam elements without shear (POU_D_E), Newmark steps with a little damping of the shortest waves. run_aster rod_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
import numpy as np
from rod import *
t0 = time.time(); m = mail("rod"); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="POU_D_E")); a = 1e-4; I = a**2/12; ca = AFFE_CARA_ELEM(MODELE=mo, POUTRE=_F(GROUP_MA="ROD", SECTION="GENERALE", CARA=("A", "IY", "IZ", "JX"), VALE=(a, I, I, 2*I))); mt = DEFI_MATERIAU(ELAS=_F(E=1/I, NU=0., RHO=1/a)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mt))          # a thin section, so that turning of the sections has no mass worth mentioning
bc = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=(_F(GROUP_NO="HELD", DX=0., DY=0., DZ=0., DRX=0., DRY=0., DRZ=0.), _F(TOUT="OUI", DZ=0., DRX=0., DRY=0.))); mom = AFFE_CHAR_MECA(MODELE=mo, FORCE_NODALE=_F(GROUP_NO="TIP", MZ=-1.)); st = MECA_STATIQUE(MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, EXCIT=(_F(CHARGE=bc), _F(CHARGE=mom)))
K = CALC_MATR_ELEM(OPTION="RIGI_MECA", MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, CHARGE=bc); M = CALC_MATR_ELEM(OPTION="MASS_MECA", MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, CHARGE=bc); nd = NUME_DDL(MATR_RIGI=K); KA = ASSE_MATRICE(MATR_ELEM=K, NUME_DDL=nd); MA = ASSE_MATRICE(MATR_ELEM=M, NUME_DDL=nd); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3)[:, 0]; o = np.argsort(X)
def bend(f): v = f.getValuesWithDescription(["DRZ"]); q = np.zeros(len(X)); q[np.array(v[1][0], int)] = v[0]; return np.diff(q[o])/np.diff(X[o])
T, C = [0.], []; u = CREA_CHAMP(OPERATION="EXTR", TYPE_CHAM="NOEU_DEPL_R", RESULTAT=st, NOM_CHAM="DEPL", NUME_ORDRE=1); C.append(bend(u)); sign = np.sign(C[0].mean()); old = None; t = 0.
for h, end, keep in STEPS:
    r = DYNA_VIBRA(TYPE_CALCUL="TRAN", BASE_CALCUL="PHYS", MATR_MASS=MA, MATR_RIGI=KA, SCHEMA_TEMPS=_F(SCHEMA="NEWMARK", BETA=.2756, GAMMA=.55), ETAT_INIT=_F(DEPL=u) if old is None else _F(RESULTAT=old), INCREMENT=_F(INST_INIT=t, PAS=h, INST_FIN=end), ARCHIVAGE=_F(PAS_ARCH=keep)); old = r; t = end
    for i in r.getIndexes()[1:]: T.append(r.getTime(i)); C.append(bend(r.getField("DEPL", i)))
judge((X[o][1:]+X[o][:-1])/2, np.array(T), sign*np.array(C), 2*len(X), time.time()-t0); CA.close()
