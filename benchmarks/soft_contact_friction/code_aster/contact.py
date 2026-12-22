"""code_aster: same benchmark as getfem_contact.py (mesh, law, press, drag, friction from the start).
Law ELAS_HYPER: C10 (I1b-3) + K/2 (J-1)^2 with C10 = G/2, GROT_GDEP, plane strain; continuous Lagrangian contact, Newton on everything.
Parameters through the environment: MSH, NU, FRIC, PRESS, DRAG, TAG, COEF, DSTEP, GEOM."""
import json, os, time
from code_aster import CA
from code_aster.Commands import *
CA.init(); P = os.environ.get; t0 = time.time()
msh, nu, fr, press, drag, tag = P("MSH"), float(P("NU", .3)), float(P("FRIC", .3)), float(P("PRESS", .3)), float(P("DRAG", 1.)), P("TAG", "run"); E = 1.; G, K = E/(2*(1+nu)), E/(3*(1-2*nu)); cf, ds, here = float(P("COEF", 100.)), float(P("DSTEP", .025)), P("HERE")
mesh = CA.Mesh(); mesh.readGmshFile(f"{here}/{msh}.msh"); mesh = MODI_MAILLAGE(reuse=mesh, MAILLAGE=mesh, ORIE_PEAU=_F(GROUP_MA_PEAU=("ARC", "SURF"))); mesh = DEFI_GROUP(reuse=mesh, MAILLAGE=mesh, CREA_GROUP_NO=_F(GROUP_MA=("TOP", "BOT")))
model = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(GROUP_MA=("CYL", "SLAB", "TOP", "BOT", "ARC", "SURF"), PHENOMENE="MECANIQUE", MODELISATION="D_PLAN"))
mat = DEFI_MATERIAU(ELAS_HYPER=_F(C10=G/2, C01=0., C20=0., K=K, RHO=0.)); cm = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT="OUI", MATER=mat))
bot = AFFE_CHAR_CINE(MODELE=model, MECA_IMPO=_F(GROUP_NO="BOT", DX=0., DY=0.)); ty = AFFE_CHAR_CINE(MODELE=model, MECA_IMPO=_F(GROUP_NO="TOP", DY=-1.)); tx = AFFE_CHAR_CINE(MODELE=model, MECA_IMPO=_F(GROUP_NO="TOP", DX=1.))
fy = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., press, 2., press)); fx = DEFI_FONCTION(NOM_PARA="INST", VALE=(0., 0., 1., 0., 2., drag))
geom = dict(ALGO_RESO_GEOM="NEWTON") if P("GEOM", "NEWTON") == "NEWTON" else dict(ALGO_RESO_GEOM="POINT_FIXE", REAC_GEOM="AUTOMATIQUE", ITER_GEOM_MAXI=30)
zone = dict(GROUP_MA_MAIT="SURF", GROUP_MA_ESCL="ARC") if P("SWAP") is None else dict(GROUP_MA_MAIT="ARC", GROUP_MA_ESCL="SURF")
zone.update(dict(ALGO_CONT="PENALISATION", ALGO_FROT="PENALISATION", COEF_PENA_CONT=float(P("PENA", 1e3)), COEF_PENA_FROT=float(P("PENA", 1e3))) if P("PENA") else dict(COEF_CONT=cf, COEF_FROT=cf, ADAPTATION=P("ADAPT", "CYCLAGE")))
cont = DEFI_CONTACT(MODELE=model, FORMULATION="CONTINUE", FROTTEMENT="COULOMB", ALGO_RESO_CONT="NEWTON", ALGO_RESO_FROT=P("FROT", "NEWTON"), ZONE=_F(COULOMB=fr, CONTACT_INIT="INTERPENETRE", **zone), **geom)
n1, n2 = max(1, round(press/.02)), max(1, round(drag/ds)); L = DEFI_LIST_REEL(DEBUT=0., INTERVALLE=(_F(JUSQU_A=1., NOMBRE=n1), _F(JUSQU_A=2., NOMBRE=n2)))
inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=L), ECHEC=_F(EVENEMENT="ERREUR", ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=2, SUBD_NIVEAU=6)); status = "completed"; res = None
arg = dict(MODELE=model, CHAM_MATER=cm, EXCIT=(_F(CHARGE=bot), _F(CHARGE=ty, FONC_MULT=fy), _F(CHARGE=tx, FONC_MULT=fx)), CONTACT=cont, COMPORTEMENT=_F(RELATION="ELAS_HYPER", DEFORMATION=P("DEFO", "GREEN_LAGRANGE"), TOUT="OUI"), INCREMENT=_F(LIST_INST=inst, INST_FIN=float(P("END", 2.))), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=float(P("TOL", 1e-4)), ITER_GLOB_MAXI=int(P("ITER", 50))), SOLVEUR=_F(METHODE="MUMPS"))
try: res = STAT_NON_LINE(**arg)
except CA.AsterError as e: status = "stopped"; msg = str(e)[:300]; print("ASTERERR", msg); res = CA.NonLinearResult() if res is None else res
try: import __main__; res = res if len(res.getIndexes()) else None
except Exception: pass
if status == "stopped":
    try: res = e.__traceback__ and res
    except Exception: pass
rows = []
if res is not None:
    res = CALC_CHAMP(reuse=res, RESULTAT=res, FORCE="REAC_NODA"); T = POST_RELEVE_T(ACTION=_F(OPERATION="EXTRACTION", INTITULE="R", RESULTAT=res, NOM_CHAM="REAC_NODA", GROUP_NO="TOP", RESULTANTE=("DX", "DY"))).EXTR_TABLE().values()
    for t, x, y in zip(T["INST"], T["DX"], T["DY"]):
        if t > 0: rows.append(["press" if t <= 1+1e-9 else "drag", press*min(t, 1), drag*max(t-1, 0), -y, x, 0])
if rows and rows[-1][2] < drag*(min(float(P("END", 2.)), 2.)-1)-1e-6: status = "stopped"
for r in rows[::max(1, len(rows)//10)]+rows[-1:]: print("ROW %s press %.3f drag %.3f N %.5f T %.5f T/N %.4f" % (*r[:5], r[4]/r[3] if r[3] else 0))
print("ASTER", tag, status, "steps", len(rows), "wall %.0f" % (time.time()-t0)); json.dump(dict(code="code_aster 18.1", tag=tag, status=status, wall=time.time()-t0, rows=rows), open(f"{here}/aster_{tag}.json", "w")); CA.close()
