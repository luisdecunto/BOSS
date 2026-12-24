"""code_aster: fin in the plane, ball axisymmetric; radiation is a boundary condition of the tool (temperatures in degrees Celsius). run_aster radiation_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
import numpy as np
from radiation import *
Z = 273.15; size = 0; res = {}
def setup(name, kind, k, rc, e, faces):
    global size
    m = groups(mesh(name), "W", "E", "S", "N"); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3); size += len(X); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="THERMIQUE", MODELISATION=kind)); mat = DEFI_MATERIAU(THER_NL=_F(LAMBDA=DEFI_CONSTANTE(VALE=k), RHO_CP=DEFI_CONSTANTE(VALE=rc))); return m, X, mo, AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat)), AFFE_CHAR_THER(MODELE=mo, RAYONNEMENT=_F(GROUP_MA=faces, SIGMA=S, EPSILON=e, TEMP_EXT=-Z))
def values(r, i, X): v = r.getField("TEMP", i).getValuesWithDescription(["TEMP"]); a = np.zeros(len(X)); a[np.array(v[1][0], int)] = v[0]; return a+Z
N_ = dict(COMPORTEMENT=_F(RELATION="THER_NL", TOUT="OUI"), NEWTON=_F(REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-9, ITER_GLOB_MAXI=40))
m, X, mo, cm, rad = setup("fin", "PLAN", KF, 1., EF, "N"); fix = AFFE_CHAR_THER(MODELE=mo, TEMP_IMPO=_F(GROUP_NO="W", TEMP=ROOT-Z))
r = THER_NON_LINE(TYPE_CALCUL="STAT", MODELE=mo, CHAM_MATER=cm, EXCIT=(_F(CHARGE=rad), _F(CHARGE=fix)), INCREMENT=_F(LIST_INST=DEFI_LIST_REEL(VALE=(0.,))), **N_); T = values(r, r.getIndexes()[-1], X); k = np.where(X[:, 1] < 1e-12)[0]; h = np.where(X[:, 1] > THICK/2-1e-12)[0]; h = h[np.argsort(X[h, 0])]
x, y = X[h, 0], EF*S*T[h]**4; f = dict(x=X[k, 0], T=T[k], heat=2*sum((x[i+2]-x[i])/6*(y[i]+4*y[i+1]+y[i+2]) for i in range(0, len(x)-2, 2)))
m, X, mo, cm, rad = setup("ball", "AXIS", KB, RC, EB, ("E", "N")); r = THER_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=_F(CHARGE=rad), ETAT_INIT=_F(CHAM_NO=CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="AFFE", MODELE=mo, AFFE=_F(TOUT="OUI", NOM_CMP="TEMP", VALE=HOT-Z))), INCREMENT=_F(LIST_INST=DEFI_LIST_REEL(VALE=tuple(map(float, TIMES)))), SCHEMA_TEMPS=_F(THETA=.5), **N_)
R = np.hypot(X[:, 0], X[:, 1]); i, j = int(np.argmin(R)), int(np.argmin(np.hypot(X[:, 0]-RB*.5**.5, X[:, 1]-RB*.5**.5))); b = dict(t=[], surface=[], middle=[])
for q in r.getIndexes(): a = values(r, q, X); b["t"].append(r.getTime(q)); b["surface"].append(a[j]); b["middle"].append(a[i])
os.chdir(HERE); judge(f, b, time.time()-T0, size); CA.close()
