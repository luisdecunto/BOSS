"""Hertz and Cattaneo-Mindlin line contact in code_aster, small strain, continuous Lagrangian contact. MESH=h1 run_aster hertz.py"""
import os, sys; sys.path[:0] = [os.environ["BLOSS_LIB"], os.environ["HERE"]]
from aster_common import *
from hertz_exact import *
msh = os.environ["MESH"]; m = CA.Mesh(); m.readGmshFile(f"{HERE}/{msh}.msh"); m = MODI_MAILLAGE(reuse=m, MAILLAGE=m, ORIE_PEAU=_F(GROUP_MA_PEAU=("ARC", "SURF"))); X = np.array(m.getCoordinates().getValues()).reshape(-1, 3)
# only the lowest part of the arc can touch; a small zone makes the search robust
con = m.getConnectivity(); arc = [c for c in m.getCells("ARC") if max(abs(X[k][0]) for k in con[c]) < .3 and max(X[k][1] for k in con[c]) < .1]; m.setGroupOfCells("CARC", arc); m = DEFI_GROUP(reuse=m, MAILLAGE=m, CREA_GROUP_NO=_F(GROUP_MA=("TOP", "BOT", "CARC")))
mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(GROUP_MA=("CYL", "SLAB", "TOP", "BOT", "ARC", "SURF"), PHENOMENE="MECANIQUE", MODELISATION="D_PLAN")); mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=NU)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat))
bot = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=_F(GROUP_NO="BOT", DX=0., DY=0.)); ty, tx = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=_F(GROUP_NO="TOP", DY=-1.)), AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=_F(GROUP_NO="TOP", DX=1.)); fy, fx = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., PRESS, 2., PRESS)), DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., 0., 2., DRAG))
zone = dict(CONTACT_INIT="INTERPENETRE", GROUP_MA_MAIT="SURF", GROUP_MA_ESCL="CARC", INTEGRATION="GAUSS", ORDRE_INT=4, COEF_CONT=100., ADAPTATION="CYCLAGE"); ct = dict(MODELE=mo, FORMULATION="CONTINUE", ALGO_RESO_CONT="NEWTON", ALGO_RESO_GEOM="NEWTON")
c1 = DEFI_CONTACT(FROTTEMENT="SANS", ZONE=_F(**zone), **ct); c2 = DEFI_CONTACT(FROTTEMENT="COULOMB", ALGO_RESO_FROT="NEWTON", ZONE=_F(COULOMB=MU, COEF_FROT=1000., **zone), **ct)          # first press without friction, as the exact solution assumes, then push with friction
def run(cont, t0_, t1_, n, **kw): return STAT_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=(_F(CHARGE=bot), _F(CHARGE=ty, FONC_MULT=fy), _F(CHARGE=tx, FONC_MULT=fx)), CONTACT=cont, COMPORTEMENT=_F(RELATION="ELAS", DEFORMATION="PETIT", TOUT="OUI"), INCREMENT=_F(LIST_INST=DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=DEFI_LIST_REEL(DEBUT=t0_, INTERVALLE=_F(JUSQU_A=t1_, NOMBRE=n))), ECHEC=_F(EVENEMENT="ERREUR", ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=2, SUBD_NIVEAU=4))), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-5, ITER_GLOB_MAXI=80), SOLVEUR=_F(METHODE="MUMPS"), **kw)
steps = []; cells = [con[c] for c in arc]
def collect(r, friction):
    r = CALC_CHAMP(reuse=r, RESULTAT=r, FORCE="REAC_NODA"); T = POST_RELEVE_T(ACTION=_F(OPERATION="EXTRACTION", INTITULE="R", RESULTAT=r, NOM_CHAM="REAC_NODA", GROUP_NO="TOP", RESULTANTE=("DX", "DY"))).EXTR_TABLE().values()
    for i, t, qx, py in zip(r.getIndexes(), T["INST"], T["DX"], T["DY"]):
        k = t*NP if t <= 1+1e-9 else (t-1)*ND
        if t < 1e-9 or abs(k-round(k)) > 1e-6 or (friction and t <= 1+1e-9): continue
        F = r.getField("DEPL", i); lc = F.getValuesWithDescription(["LAGS_C"], ["CARC"]); p = dict(zip(lc[1][0], lc[0])); f = {}
        if friction: lf = F.getValuesWithDescription(["LAGS_F1"], ["CARC"]); f = dict(zip(lf[1][0], lf[0]))
        pn = {a: max(0., -b) for a, b in p.items()}; qn = {a: MU*pn[a]*f.get(a, 0.) for a in p}
        # The pressure in the nodes jumps between corners and middles of the quadratic cells (+7 %, -15 %); its average over each cell is smooth.
        mean = lambda v: np.array([(v[c[0]]+v[c[1]]+4*v[c[2]])/6 for c in cells]); pn, qn = mean(pn), mean(qn); steps.append((-py, qx, np.array([X[c[2], 0] for c in cells]), pn, qn)); print("P %.4e Q %.4e Q/muP %.3f peak %.4f exact %.4f" % (-py, qx, qx/-py/MU, pn.max(), 2*-py/np.pi/half_width(-py)), flush=True)
a = run(c1, 0., 1., NP); collect(a, False); b = run(c2, 1., 2., ND, ETAT_INIT=_F(EVOL_NOLI=a)); collect(b, True); save("hertz_"+msh, dofs=2*len(X), **compare(steps)); CA.close()
