"""code_aster: Mandel's problem with the coupled model for wet porous solids (THM). N=16 SUB=1 run_aster mandel_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]; n_, ns = os.environ["N"], int(os.environ["SUB"])
from aster_common import *
import numpy as np
from mandel import *
SMALL = 1e-4          # the model updates the pore space with the strain; the exact solution is for tiny strains, so the force is tiny and the results are scaled back
m = groups(mesh("block"+n_), "W", "E", "S", "N"); m = MODI_MAILLAGE(reuse=m, MAILLAGE=m, ORIE_PEAU=_F(GROUP_MA_PEAU="N")); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="D_PLAN_HMS"))
one, zero, perm = DEFI_CONSTANTE(VALE=1.), DEFI_CONSTANTE(VALE=0.), DEFI_CONSTANTE(VALE=KAPPA)
mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=NU, RHO=0., ALPHA=0.), COMP_THM="LIQU_SATU", THM_LIQU=_F(RHO=1., UN_SUR_K=0., ALPHA=0., VISC=one, D_VISC_TEMP=zero), THM_INIT=_F(PRE1=0., PORO=.4), THM_DIFFU=_F(RHO=1., BIOT_COEF=1., PESA_X=0., PESA_Y=0., PESA_Z=0., PERM_IN=perm))
cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat)); fix = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=(_F(GROUP_NO="W", DX=0.), _F(GROUP_NO="S", DY=0.), _F(GROUP_NO="E", PRE1=0.)), LIAISON_UNIF=_F(GROUP_NO="N", DDL="DY")); load = AFFE_CHAR_MECA(MODELE=mo, PRES_REP=_F(GROUP_MA="N", PRES=FORCE*SMALL)); T = steps(ns); inst = DEFI_LIST_REEL(VALE=tuple(float(t) for t in T))
r = STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=(_F(CHARGE=fix), _F(CHARGE=load)), COMPORTEMENT=_F(RELATION="KIT_HM", RELATION_KIT=("ELAS", "LIQU_SATU", "HYDR_UTIL"), PARM_THETA=1.), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-8, ITER_GLOB_MAXI=20))
X = np.array(m.getCoordinates().getValues()).reshape(-1, 3); S = [k for k in m.getNodes("S")]; mid, pl, tt, prof = [], [], [], {}
for i in r.getIndexes():
    t = r.getTime(i)
    if t < 1e-12: continue
    F = r.getField("DEPL", i); v = F.getValuesWithDescription(["PRE1"], ["S"]); k = np.array(v[1][0]); o = np.argsort(X[k, 0]); p = np.array(v[0])[o]; u = F.getValuesWithDescription(["DY"], ["N"])[0]; p = p/SMALL; mid.append(p[0]); pl.append(float(u[0])/SMALL); tt.append(t)
    for z in SHOW:
        if abs(t-z) < 1e-9: prof[z] = (X[k, 0][o], p)
save("mandel_"+n_, unknowns=int(2*len(X)+(int(n_)+1)**2), steps=len(tt), **evaluate(tt, mid, pl, prof)); CA.close()
