"""Front of a reaction that feeds itself, in a round tube with a flow. Lengths / front thickness, speeds / front speed without flow:
dC/dt + E 2 (1 - r2/A2) dC/dz = laplace C + 2 C2 (1 - C); C = 1 behind the front (small z), 0 ahead. A = tube radius, E = mean flow, positive = with the front.
The product made in the tube gives the front speed relative to the mean flow: integral of the reaction / cross-section."""
import csv, json, os
import numpy as np
TUBES = (3., 5.8, 8.8); FLOW = np.r_[np.arange(0, -11.6, -.5), np.arange(.5, 7.1, .5)]; SAME = ((8.8, -10.), (8.8, -5.), (8.8, 5.))          # SAME: cases that both tools do
NARROW = (.25, 48.)                                         # thin tube, fast flow: the flow only mixes, diffusion becomes 1 + (E A)**2/48 (Taylor, Aris), and the front speed its root
mixing = lambda A, E: np.sqrt(1+(E*A)**2/48)
def box(A, E): s = A*np.abs(E); return 20.+(1.6*s if A > 1 else 40.)                    # half length of the piece of tube
def measured(): return [tuple(float(r[k]) for k in ("tube", "flow", "front")) for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/fronts.csv") if l[0] != "#")]
def save(d): print("RESULT", {k: v for k, v in d.items() if not isinstance(v, (list, dict))}); json.dump(d, open("front.json", "w"), default=float)
