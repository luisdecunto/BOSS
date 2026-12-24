"""code_aster: metal cylinder against a rigid wall, to be compared with Wilkins and Guinan (1973). MAT, L0 (mm), U (m/s), N (cells across the radius) through the environment.
Strength laws from the paper (fitted there to one shot per metal). The paper gives no elastic constants; their sources are in case.yaml."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import math
P = os.environ; mt, L0, U = P["MAT"], float(P["L0"])*1e-3, float(P["U"]); E, nu, rho, Y = dict(steel1090=(2.07e11, .29, 7850., lambda e: 1.2e9), tantalum=(1.86e11, .34, 16660., lambda e: .9e9), aluminium6061T6=(6.9e10, .33, 2700., lambda e: 3e8+1.5e8*e/(.035+e)), copperOFHC=(1.235e11, .35, 8900., lambda e: 1.2e8+5e8*e/(.14+e)))[mt]
m = groups(mesh(f"cyl_{P['L0']}_{N}"), "W", "S", "P10", "P01"); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="AXIS_SI")); pts = []
for e in (0., .005, .01, .02, .04, .07, .1, .15, .2, .3, .4, .6, .8, 1., 1.5, 2., 3., 5.): pts += [Y(e)/E+e, Y(e)+1e3*e]
mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=nu, RHO=rho), TRACTION=_F(SIGM=DEFI_FONCTION(NOM_PARA="EPSI", VALE=pts, PROL_DROITE="LINEAIRE"))); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat))
fix = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=(_F(GROUP_NO="S", DY=0.), _F(GROUP_NO="W", DX=0.))); v0 = CREA_CHAMP(TYPE_CHAM="NOEU_DEPL_R", OPERATION="AFFE", MODELE=mo, AFFE=(_F(TOUT="OUI", NOM_CMP=("DX", "DY"), VALE=(0., -U)), _F(GROUP_NO="S", NOM_CMP=("DX", "DY"), VALE=(0., 0.))))
T = max(3.2*L0/U*(1-math.exp(-rho*U*U/2/Y(.3))), 2.5*L0/math.sqrt(E/rho)); li = DEFI_LIST_REEL(DEBUT=0., INTERVALLE=_F(JUSQU_A=T, NOMBRE=int(P.get("STEPS", 160)))); inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=li), ECHEC=_F(ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=2, SUBD_NIVEAU=5))
r = DYNA_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=_F(CHARGE=fix), COMPORTEMENT=_F(RELATION="VMIS_ISOT_TRAC", DEFORMATION="GDEF_LOG"), ETAT_INIT=_F(VITE=v0), SCHEMA_TEMPS=_F(SCHEMA="HHT", ALPHA=-.05, FORMULATION="DEPLACEMENT"), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-4, ITER_GLOB_MAXI=30))
a, t = at(r, "P10", ("DX",)); b, _ = at(r, "P01", ("DY",)); L = [1+x/L0 for x in b["DY"]]; k = L.index(min(L)); tail = L[k:]; save(f"impact_{mt}_{P['L0']}_{P['U']}_{N}"+P.get("TAG", ""), ratio=sum(tail)/len(tail), ratio_min=min(L), t_min=t[k], t_end=t[-1], foot=a["DX"][-1]*1e3, steps=len(t), t=t, L=L); CA.close()
