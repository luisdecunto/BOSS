"""code_aster: creep of a thick tube under pressure, law LEMAITRE without hardening = Norton. N=20 run_aster creep.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]; n_ = os.environ["N"]
from aster_common import *
import numpy as np, creep_exact as ex
m = groups(mesh("tube"+n_), "W", "E", "S", "N"); m = MODI_MAILLAGE(reuse=m, MAILLAGE=m, ORIE_PEAU=_F(GROUP_MA_PEAU="W")); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="AXIS_SI")); mat = DEFI_MATERIAU(ELAS=_F(E=ex.E, NU=ex.NU), LEMAITRE=_F(N=ex.N, UN_SUR_K=ex.A**(1/ex.N), UN_SUR_M=0.)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat))
fix = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=_F(GROUP_NO=("S", "N"), DY=0.)); push = AFFE_CHAR_MECA(MODELE=mo, PRES_REP=_F(GROUP_MA="W", PRES=ex.PR)); t1 = ex.TEND*1e-6; ramp = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., t1, 1.), PROL_DROITE="CONSTANT"); L = [0., t1]+[float(t) for t in np.geomspace(t1*1e3, ex.TEND, 60)]; inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=DEFI_LIST_REEL(VALE=tuple(L))), ECHEC=_F(ACTION="DECOUPE"))
r = STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=(_F(CHARGE=fix), _F(CHARGE=push, FONC_MULT=ramp)), COMPORTEMENT=_F(RELATION="LEMAITRE", RESI_INTE=1e-9), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-8, ITER_GLOB_MAXI=30)); r = CALC_CHAMP(reuse=r, RESULTAT=r, CONTRAINTE="SIGM_NOEU")
X = np.array(m.getCoordinates().getValues()).reshape(-1, 3); ids = r.getIndexes(); L = [r.getTime(i) for i in ids]; hoop = []; u = []
for i in ids[1:]:
    f = r.getField("SIGM_NOEU", i).getValuesWithDescription(["SIZZ"], ["S"]); k = np.array(f[1][0]); o = np.argsort(X[k, 0]); hoop.append(np.array(f[0])[o].tolist()); x = X[k, 0][o]; d = r.getField("DEPL", i).getValuesWithDescription(["DX"], ["S"]); u.append(float(np.array(d[0])[np.argmin(X[np.array(d[1][0]), 0])]))
v = (u[-1]-u[-2])/(L[-1]-L[-2]); e = ex.st(x); save("creep_"+n_, speed=v, speed_exact=float(ex.speed(1.)), hoop_error=float(np.abs(np.array(hoop[-1])/e-1).max()), elastic_error=float(np.abs(np.array(hoop[0])/ex.lame_t(x)-1).max()), t=L[1:], r=x.tolist(), hoop=hoop, u=u); CA.close()
