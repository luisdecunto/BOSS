"""code_aster: tube wall under steady pull and heating cycles, plane stress, law VMIS_ISOT_LINE without hardening. N=20 run_aster bree_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
import numpy as np
from bree import *
H, AL = .2, 1e-5; m = groups(mesh("wall"+N), "W", "E", "S", "N"); m = MODI_MAILLAGE(reuse=m, MAILLAGE=m, ORIE_PEAU=_F(GROUP_MA_PEAU="N")); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3); k0 = int(np.argmin(np.hypot(X[:, 0]+.5, X[:, 1]))); m.setGroupOfNodes("P0", [k0]); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="C_PLAN")); res = {}
mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=.3, ALPHA=AL), ECRO_LINE=_F(D_SIGM_EPSI=0., SY=SY)); fix = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=(_F(GROUP_NO="S", DY=0.), _F(GROUP_NO="P0", DX=0.)), LIAISON_UNIF=_F(GROUP_NO="N", DDL="DY")); ramp = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., 1.), PROL_DROITE="CONSTANT")
for name, (Xb, Yb) in CASES.items():
    # time 0 to 1: pull; then every cycle takes 2: hot in the middle, cold at the end
    f = FORMULE(NOM_PARA=("X",), VALE="X*%r" % float(thermal(Yb, 1.)/AL)); hot = CREA_CHAMP(TYPE_CHAM="NOEU_NEUT_F", OPERATION="AFFE", MAILLAGE=m, AFFE=_F(TOUT="OUI", NOM_CMP="X1", VALE_F=f)); geo = CREA_CHAMP(TYPE_CHAM="NOEU_GEOM_R", OPERATION="EXTR", MAILLAGE=m, NOM_CHAM="GEOMETRIE"); hot = CREA_CHAMP(TYPE_CHAM="NOEU_NEUT_R", OPERATION="EVAL", CHAM_F=hot, CHAM_PARA=geo); hot = CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="ASSE", MAILLAGE=m, ASSE=_F(TOUT="OUI", CHAM_GD=hot, NOM_CMP="X1", NOM_CMP_RESU="TEMP")); cold = CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="AFFE", MAILLAGE=m, AFFE=_F(TOUT="OUI", NOM_CMP="TEMP", VALE=0.))
    T = CREA_RESU(TYPE_RESU="EVOL_THER", OPERATION="AFFE", AFFE=[_F(NOM_CHAM="TEMP", CHAM_GD=c, INST=t) for t, c in [(0., cold), (1., cold)]+[(2.+k, hot if k % 2 == 0 else cold) for k in range(2*NC)]]); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat), AFFE_VARC=_F(TOUT="OUI", NOM_VARC="TEMP", EVOL=T, VALE_REF=0.))
    load = AFFE_CHAR_MECA(MODELE=mo, PRES_REP=_F(GROUP_MA="N", PRES=-Xb*SY)); inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=DEFI_LIST_REEL(DEBUT=0., INTERVALLE=(_F(JUSQU_A=1., NOMBRE=4), _F(JUSQU_A=1.+2*NC, NOMBRE=20*NC)))), ECHEC=_F(ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=4, SUBD_NIVEAU=3))
    r = STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=(_F(CHARGE=fix), _F(CHARGE=load, FONC_MULT=ramp)), COMPORTEMENT=_F(RELATION="VMIS_ISOT_LINE", DEFORMATION="PETIT"), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-7, ITER_GLOB_MAXI=40)); hist = []
    for i in r.getIndexes():
        t = r.getTime(i)
        if t < 1e-9 or abs(t*10-round(t*10)) > 1e-6 and t > 1: continue
        u = r.getField("DEPL", i).getValuesWithDescription(["DY"], ["N"])[0][0]; hist.append((min(t, 1.), 0. if t <= 1 else 1-abs((t-1) % 2-1), float(u/H*E/SY), t))
    c = [h[2] for h in hist if abs((h[3]-1) % 2) < 1e-6 or abs((h[3]-1) % 2-2) < 1e-6]; g = c[-1]-c[-2]; ex = growth(Xb, Yb); res[name] = dict(X=Xb, Y=Yb, growth=g, exact=ex, error=g/ex-1 if ex else g, history=hist); print("CASE", name, g, ex, len(c))
save("bree_"+N, cases=res, unknowns=2*len(X)); CA.close()
