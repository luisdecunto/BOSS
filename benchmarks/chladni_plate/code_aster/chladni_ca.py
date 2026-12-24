"""code_aster: thin plate cells with three corners (DKT, no shear)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import numpy as np
from chladni import *
h, n = .001, int(N); m = groups(mesh("plate"+N), "W"); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="DKT")); ca = AFFE_CARA_ELEM(MODELE=mo, COQUE=_F(GROUP_MA="BODY", EPAIS=h)); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3)[:, :2]; q = np.rint(X*n).astype(int)
def run_plate(nu, count):
    mt = DEFI_MATERIAU(ELAS=_F(E=12*(1-nu**2)/h**3, NU=nu, RHO=1/h)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mt)); bc = AFFE_CHAR_MECA(MODELE=mo, DDL_IMPO=_F(TOUT="OUI", DX=0., DY=0., DRZ=0.)); K = CALC_MATR_ELEM(OPTION="RIGI_MECA", MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, CHARGE=bc); M = CALC_MATR_ELEM(OPTION="MASS_MECA", MODELE=mo, CHAM_MATER=cm, CARA_ELEM=ca, CHARGE=bc); nd = NUME_DDL(MATR_RIGI=K); KA = ASSE_MATRICE(MATR_ELEM=K, NUME_DDL=nd); MA = ASSE_MATRICE(MATR_ELEM=M, NUME_DDL=nd)
    out, cut = [], [.8, 20, 40, 60, 80, 100, 115] if count > 60 else [.8, 20, 40, 60]          # bands of the frequency; the free movements of the plate (0) stay out
    for a, b in zip(cut, cut[1:]):
        md = CALC_MODES(MATR_RIGI=KA, MATR_MASS=MA, OPTION="BANDE", CALC_FREQ=_F(FREQ=(a, b))); f = md.getAccessParameters()["FREQ"]
        for i, v in zip(md.getIndexes(), f): z, (nodes_, _) = md.getField("DEPL", i).getValuesWithDescription(["DZ"]); W = np.zeros((n+1, n+1)); W[q[nodes_, 0], q[nodes_, 1]] = z; out.append((2*np.pi*v, W))
    return sorted(out, key=lambda s: s[0])[:count]
judge(run_plate, 6*len(X)); CA.close()
