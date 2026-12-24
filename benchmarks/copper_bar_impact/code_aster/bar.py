"""code_aster, impact: copper bar (radius 3.2 mm, length 32.4 mm) hits a rigid smooth wall at 227 m/s. Axisymmetric, large plastic strain, 80 microseconds.
Published codes agree on a final length of about 21.4 mm and a foot radius of 7.0 to 7.2 mm (McCarty 1993). Own check: energy balance."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from aster_common import *
import math
E, nu, rho, sy, Hh, V = 1.17e11, .35, 8930., 4e8, 1e8, 227.; ET = E*Hh/(E+Hh); m = groups(mesh("bar"+N), "W", "S", "P10", "P01"); mo = AFFE_MODELE(MAILLAGE=m, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="AXIS_SI")); mat = DEFI_MATERIAU(ELAS=_F(E=E, NU=nu, RHO=rho), ECRO_LINE=_F(D_SIGM_EPSI=ET, SY=sy)); cm = AFFE_MATERIAU(MAILLAGE=m, AFFE=_F(TOUT="OUI", MATER=mat))
fix = AFFE_CHAR_CINE(MODELE=mo, MECA_IMPO=(_F(GROUP_NO="S", DY=0.), _F(GROUP_NO="W", DX=0.))); v0 = CREA_CHAMP(TYPE_CHAM="NOEU_DEPL_R", OPERATION="AFFE", MODELE=mo, AFFE=(_F(TOUT="OUI", NOM_CMP=("DX", "DY"), VALE=(0., -V)), _F(GROUP_NO="S", NOM_CMP=("DX", "DY"), VALE=(0., 0.))))
li = DEFI_LIST_REEL(DEBUT=0., INTERVALLE=_F(JUSQU_A=8e-5, NOMBRE=int(os.environ.get("STEPS", 160)))); inst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=li), ECHEC=_F(ACTION="DECOUPE", SUBD_METHODE="MANUEL", SUBD_PAS=2, SUBD_NIVEAU=5))
r = DYNA_NON_LINE(MODELE=mo, CHAM_MATER=cm, EXCIT=_F(CHARGE=fix), COMPORTEMENT=_F(RELATION="VMIS_ISOT_LINE", DEFORMATION="GDEF_LOG"), ETAT_INIT=_F(VITE=v0), SCHEMA_TEMPS=_F(SCHEMA="HHT", ALPHA=-.05, FORMULATION="DEPLACEMENT"), INCREMENT=_F(LIST_INST=inst), NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1), CONVERGENCE=_F(RESI_GLOB_RELA=1e-5, ITER_GLOB_MAXI=30), ENERGIE=_F())
a, t = at(r, "P10", ("DX", "DY")); b, _ = at(r, "P01", ("DX", "DY")); en = RECU_TABLE(CO=r, NOM_TABLE="PARA_CALC").EXTR_TABLE().values(); k0 = .5*rho*math.pi*3.2e-3**2*32.4e-3*V**2/(2*math.pi)
try: last = {k: v[-1] for k, v in en.items() if isinstance(v[-1], float)}
except Exception: last = {}
val = lambda f: f.getValuesWithDescription(["DX", "DY"]); idx = r.getIndexes(); F = [val(r.getField("DEPL", i)) for i in idx[::4]]; json.dump(dict(xyz=list(m.getCoordinates().getValues()), t=[t[i] for i in range(0, len(t), 4)], node=list(F[0][1][0]), cmp=list(F[0][1][1]), val=[list(f[0]) for f in F]), open(f"{HERE}/bar_field_{N}.json", "w"))
vf = r.getField("VITE", idx[-1])
save("bar_"+N, final_length_mm=1e3*(32.4e-3+b["DY"][-1]), foot_radius_mm=1e3*(3.2e-3+a["DX"][-1]), t_end=t[-1], steps=len(t), start_kinetic_per_radian=k0, energies=last, t=t, length=[1e3*(32.4e-3+x) for x in b["DY"]], foot=[1e3*(3.2e-3+x) for x in a["DX"]]); CA.close()
