"""Shared part of the code_aster tests: read a mesh, save results. Files are given by absolute path in HERE."""
import json, os, time
from code_aster import CA
from code_aster.Commands import *
CA.init(); HERE, T0 = os.environ["HERE"], time.time(); N = os.environ.get("N", "")


def mesh(name): m = CA.Mesh(); m.readGmshFile(f"{HERE}/{name}.msh"); return m
def mail(name): m = CA.Mesh(); m.readAsterFile(f"{HERE}/{name}.mail"); return m
def groups(m, *names): return DEFI_GROUP(reuse=m, MAILLAGE=m, CREA_GROUP_NO=_F(GROUP_MA=names))
def save(name, **d): d["wall"] = time.time()-T0; json.dump(d, open(f"{HERE}/{name}.json", "w"), indent=1, default=float); print("RESULT", name, {k: v for k, v in d.items() if not isinstance(v, (list, dict))}, flush=True)
def at(res, g, cmp, field="DEPL"): t = POST_RELEVE_T(ACTION=_F(OPERATION="EXTRACTION", INTITULE="A", RESULTAT=res, NOM_CHAM=field, GROUP_NO=g, NOM_CMP=cmp)).EXTR_TABLE().values(); return {c: t[c] for c in cmp}, t.get("INST")
