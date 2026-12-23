"""Long crack in a wet gel (Biot, liquid and network incompressible, plane strain), pulled open far away. Close to the tip liquid flows in, farther out it has no time to.
grow  the crack runs steadily, its faces are open to a liquid without pressure; length 1 = liquid diffusion / crack speed.      hold  the crack stands still, its faces are sealed and it is loaded suddenly; length 1 = distance the liquid has diffused at time 1.
Shear modulus 1, load K = 1 far away. Sought: load at the tip K_tip. Mesh: upper half of a disc around the tip, cells grow with the distance."""
import json
import numpy as np
G, KG = 1., (1., 2., 10., 50.)                              # KG = bulk modulus / shear modulus of the drained gel (the solid with its liquid free to move)
nu = lambda k: (3*k-2*G)/(2*(3*k+G)); PERM = lambda k: 1/(k+4*G/3)          # permeability such that the liquid diffuses with coefficient 1
PAPER = {1.: 1.738, 2.: 1.422, 10.: 1.095, 50.: 1.020}                  # K / K_tip of the growing crack, Noselli et al. 2016, Fig. 5 (solid lines, read from the vector graphics)
EXACT = lambda k: float(np.sqrt(2*(1-nu(k))))               # K / K_tip of the standing crack. The stress of a slowly / quickly varying row of dislocations differs by the factor 2 (1-nu); the crack takes the square root of it (Wiener-Hopf, kernel even in the wave number)
SIMPLE = lambda k: 2*(1-nu(k))                              # what the growing crack comes to in our runs; for comparison only
R0, R1, SUB, BLOCKS = 1e-4, 1e3, 6, 2.**np.arange(10)/(6*1023)          # standing crack: blocks of 6 equal time steps, each block with steps twice as long, up to time 1
def mesh(n):
    """n cells per quarter turn; points x, triangles c (counter-clockwise)"""
    m = 2*n; q = 1+np.pi/m; k = int(np.ceil(np.log(R1/R0)/np.log(q))); r = np.r_[np.geomspace(R0, R1, k+1)]; a = np.linspace(0, np.pi, m+1); x = np.vstack([[0, 0]]+[np.c_[s*np.cos(a), s*np.sin(a)] for s in r]); x[np.abs(x) < 1e-13] = 0; I = lambda i, j: 1+i*(m+1)+j; c = [(0, I(0, j), I(0, j+1)) for j in range(m)]
    for i in range(k):
        for j in range(m): A, B, C, D = I(i, j), I(i+1, j), I(i+1, j+1), I(i, j+1); c += [(A, B, C), (A, C, D)] if (i+j) % 2 else [(A, B, D), (B, C, D)]
    return x, np.array(c)
def far(x):                                                 # movement and pressure far away: the crack solution of a solid that cannot change its volume
    r, a = np.maximum(np.hypot(*x), 1e-30), np.arctan2(x[1], x[0]); f = np.sqrt(r/2/np.pi)/(2*G); return f*np.cos(a/2)*(1-np.cos(a)), f*np.sin(a/2)*(1-np.cos(a)), -np.cos(a/2)/np.sqrt(2*np.pi*r)
def tip(x, uy, k):                                          # load at the tip from the shape of the opened crack
    r = -x; s = (r > 3e-3) & (r < 5e-2); K = uy[s]*G/(2*(1-nu(k)))*np.sqrt(2*np.pi/r[s]); return float(np.polyfit(r[s], K, 1)[1])
def judge(o, wall, unknowns):
    """o[load][k] = dict(x, uy of the crack face, r, p on the line ahead)"""
    d = dict(wall=wall, unknowns=unknowns)
    for load, ref in (("grow", PAPER.get), ("hold", EXACT)):
        for k in KG: q = o[load][k]; d[f"{load}_{k:g}"] = 1/tip(np.array(q["x"]), np.array(q["uy"]), k); d[f"{load}_{k:g}_ref"] = float(ref(k)); d[f"{load}_{k:g}_simple"] = float(SIMPLE(k))
    print("RESULT", {a: float(f"{b:.5g}") for a, b in d.items()}); d["curves"] = {l: {f"{k:g}": {a: np.array(b).tolist() for a, b in o[l][k].items()} for k in KG} for l in o}; json.dump(d, open("gel.json", "w"))
