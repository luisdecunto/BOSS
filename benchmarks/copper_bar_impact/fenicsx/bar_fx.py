"""FEniCSx: the copper bar with the explicit solver of the benchmark impact_wilkins1973 (large plastic strain, F-bar cells). python bar_fx.py CELLS"""
import json, os, sys; sys.path.insert(0, os.path.join(os.environ["BLOSS_LIB"], "..", "benchmarks", "impact_wilkins1973", "fenicsx"))
import impact
n = int(sys.argv[1]); impact.RADIUS, impact.TEND = 3.2e-3, 8e-5; impact.MATS["bar"] = (1.17e11, .35, 8930., 4e8, 1e8*1e6, 1e6)          # yield stress 400 MPa + 100 MPa x plastic strain
d = impact.shot("bar", 32.4, 227., n); d.update(final_length_mm=32.4*d["L"][-1], foot_radius_mm=3.2+d["foot_mm"], length=[32.4*x for x in d.pop("L")]); json.dump(d, open(f"bar_{n}.json", "w")); print("RESULT", n, {a: b for a, b in d.items() if not isinstance(b, list)})
