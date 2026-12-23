"""Speed in the cross-section x = 1.6 and pressure drop. python read.py CELLS FOLDER ..."""
import glob, re, sys
from duct import *
n = int(sys.argv[1]); num = r"[-+]?[\d.]+(?:e[-+]?\d+)?"; h = 1/n; c = (np.arange(n)+.5)*h
def field(p): t = open(p).read(); i = t.index("internalField"); a = t.index("(", i); return np.array(re.findall(num, t[a:t.index(";", a)]), float)
for d in sys.argv[2:]:
    T = max((g for g in glob.glob(d+"/[0-9]*") if not g.endswith("/0")), key=lambda g: float(g.split("/")[-1])); U = field(T+"/U").reshape(n, n, 2*n, 3)[..., 0]/MEAN; np.savez_compressed(f"fields_{d}.npz", u=U.astype("f4")); p = field(T+"/p").reshape(n, n, 2*n).mean((0, 1)); i = int(1.6*n); u = .5*(U[:, :, i-1]+U[:, :, i]); a, b = int(1.4*n), int(1.8*n); z, y = np.meshgrid(c, c, indexing="ij"); judge(d, y.ravel(), z.ravel(), u.ravel(), (p[a]-p[b])/((b-a)*h)/(NU*MEAN), float(re.findall(r"ClockTime = ([\d.]+)", open(d+"/run.log").read())[-1]), 4*2*n**3)
