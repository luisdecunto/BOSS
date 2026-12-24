"""code_aster: water content solved with the heat equation (same equation), nonlinear for the spot. N=40 run_aster drying_ca.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
import numpy as np
from drying import *
out, size = {}, 0
def weights(X, C):                                          # integral of each node's shape function x r
    w = np.zeros(len(X)); g, h = np.polynomial.legendre.leggauss(3); q = len(C[0]); s = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)][:q]); C = np.array(C); a = X[C[:, 2]]-X[C[:, 0]]; mid = (X[C[:, 2]]+X[C[:, 0]])/2
    for x, wx in zip(g, h):
        for y, wy in zip(g, h):
            c = (1+s[:4, 0]*x)*(1+s[:4, 1]*y)/4; N_ = c if q == 4 else np.r_[c*(s[:4, 0]*x+s[:4, 1]*y-1), [(1-x*x)*(1+s[k, 1]*y)/2 if k in (4, 6) else (1+s[k, 0]*x)*(1-y*y)/2 for k in (4, 5, 6, 7)]]
            f = wx*wy*a[:, 0]*a[:, 1]/4*(mid[:, 0]+x*a[:, 0]/2); [np.add.at(w, C[:, k], N_[k]*f) for k in range(q)]
    return w
for part in ("slice", "spot"):
    wet = part == "spot"; m = groups(mesh(part+N), "E", "N"); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3); times = T_SPOT if wet else T_SLICE; mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="THERMIQUE", MODELISATION="AXIS")); q = 4 if wet else 8; w = weights(X, [c for c in m.getConnectivity() if len(c) == q]); size += len(X); near = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)))
    lam = DEFI_FONCTION(NOM_PARA="TEMP", VALE=(-1., 1e-7, 0., 1e-7, 1., 1.), PROL_GAUCHE="CONSTANT", PROL_DROITE="LINEAIRE") if wet else DEFI_CONSTANTE(VALE=D); mat = DEFI_MATERIAU(THER_NL=_F(LAMBDA=lam, RHO_CP=DEFI_CONSTANTE(VALE=1.))); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat)); start = CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="AFFE", MODELE=mo, AFFE=[_F(TOUT="OUI", NOM_CMP="TEMP", VALE=1.)]) if not wet else None
    if wet: z = spot(np.hypot(X[:, 0], X[:, 1]), 1.); k = np.where(z > 0)[0]; start = CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="AFFE", MODELE=mo, AFFE=[_F(TOUT="OUI", NOM_CMP="TEMP", VALE=0.)]); names = [m.getNodeName(int(i)) for i in k] if hasattr(m, "getNodeName") else [str(i+1) for i in k]; start = CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="AFFE", MODELE=mo, AFFE=[_F(TOUT="OUI", NOM_CMP="TEMP", VALE=0.)]+[_F(NOEUD=a, NOM_CMP="TEMP", VALE=float(z[i])) for a, i in zip(names, k)])
    dry = AFFE_CHAR_THER(MODELE=mo, ECHANGE=_F(GROUP_MA=("E", "N"), COEF_H=0. if wet else HM, TEMP_EXT=0.))
    r = THER_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=_F(CHARGE=dry), COMPORTEMENT=_F(RELATION="THER_NL", TOUT="OUI"), ETAT_INIT=_F(CHAM_NO=start), INCREMENT=_F(LIST_INST=DEFI_LIST_REEL(VALE=tuple(map(float, times)))), SCHEMA_TEMPS=_F(THETA=.57 if wet else .5), NEWTON=_F(REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-8, ITER_GLOB_MAXI=30))
    axis = np.where(X[:, 0] < 1e-9)[0]; axis = axis[np.argsort(X[axis, 1])]; dia = np.where(np.abs(X[:, 0]-X[:, 1]) < 1e-9)[0]; dia = dia[np.argsort(X[dia, 0])]; o = dict(t=[], left=[], centre=[], rim=[]) if not wet else dict(t=[], total=[], centre=[], edge=[], edge45=[])
    for i in r.getIndexes():
        v = r.getField("TEMP", i).getValuesWithDescription(["TEMP"]); a = np.zeros(len(X)); a[np.array(v[1][0], int)] = v[0]; o["t"].append(r.getTime(i)); o["centre"].append(a[near(0, 0)])
        if wet: o["total"].append(4*np.pi*w@a); o["edge"].append(measured_edge(X[axis, 1], a[axis])); o["edge45"].append(measured_edge(np.hypot(X[dia, 0], X[dia, 1]), a[dia]))
        else: o["left"].append(w@a/w.sum()); o["rim"].append(a[near(RAD, HALF)])
    out[part] = o
os.chdir(HERE); judge(out, time.time()-T0, size); CA.close()
