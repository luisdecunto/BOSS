"""code_aster: ring cells of six nodes, steps in time with its standard setting (theta .57, almost second order). run_aster egg_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
import numpy as np
from egg import *
t0 = time.time(); m = CA.Mesh(); m.readGmshFile(f"{HERE}/egg.msh"); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="THERMIQUE", MODELISATION="AXIS")); mt = {n: DEFI_MATERIAU(THER=_F(LAMBDA=LAM[n], RHO_CP=RHOC[n])) for n in LAM}; cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=(_F(GROUP_MA="YOLK", MATER=mt["yolk"]), _F(GROUP_MA="WHITE", MATER=mt["white"])))
a = int(np.argmin(np.hypot(X[:, 0], X[:, 1]))); near = np.argsort(np.hypot(X[:, 0]-RW, X[:, 1]))[:9]; P = X[near]; J = np.c_[np.ones(9), P[:, 0]-RW, P[:, 1], (P[:, 0]-RW)**2, (P[:, 0]-RW)*P[:, 1], P[:, 1]**2]; w = np.linalg.pinv(J)[0]; out = {}
for k, phases in METHODS.items():
    t, V, times = 0., [], [0.]
    for L, T in phases: n = round(L/DT); V += [t, T, t+L-1e-6, T]; times += [t+L*(i+1)/n for i in range(n)]; t += L
    water = DEFI_FONCTION(NOM_PARA="INST", VALE=V, PROL_DROITE="CONSTANT", INTERPOL="LIN"); load = AFFE_CHAR_THER_F(MODELE=mo, ECHANGE=_F(GROUP_MA="SHELL", COEF_H=DEFI_CONSTANTE(VALE=FILM), TEMP_EXT=water))
    r = THER_LINEAIRE(MODELE=mo, CHAM_MATER=cm, EXCIT=_F(CHARGE=load), ETAT_INIT=_F(VALE=START), INCREMENT=_F(LIST_INST=DEFI_LIST_REEL(VALE=tuple(times))), SCHEMA_TEMPS=_F(THETA=.57)); H = []
    for i in r.getIndexes(): v = r.getField("TEMP", i).getValuesWithDescription(["TEMP"]); q = np.zeros(len(X)); q[np.array(v[1][0], int)] = v[0]; H.append((r.getTime(i), q[a], w@q[near]))
    out[k] = np.array(H)
judge(out, len(X), time.time()-t0); CA.close()
