"""code_aster, axisymmetric, HHT scheme. N=80 run_aster wave_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
from wave import *
n = int(N); dt = T/n; m = groups(mesh("bar"), "W", "S", "P01"); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="AXIS")); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=DEFI_MATERIAU(ELAS=_F(E=E, NU=0., RHO=RHO))))
fix = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=_F(GROUP_NO="W", DX=0.)); push = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=_F(GROUP_NO="S", DY=1.)); path = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 2*END, 2*V*END)); K = int(round(END/dt))
r = DYNA_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=(_F(CHARGE=fix), _F(CHARGE=push, FONC_MULT=path)), COMPORTEMENT=_F(RELATION="ELAS", DEFORMATION="PETIT"), SCHEMA_TEMPS=_F(SCHEMA="HHT", ALPHA=-.05, FORMULATION="DEPLACEMENT"), INCREMENT=_F(LIST_INST=DEFI_LIST_REEL(DEBUT=0., INTERVALLE=_F(JUSQU_A=K*dt, NOMBRE=K))), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-8, ITER_GLOB_MAXI=20))
v, t = at(r, "P01", ("DY",)); os.chdir(HERE); judge("wave", t, v["DY"], unknowns=2*m.getNumberOfNodes()); CA.close()
