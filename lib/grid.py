"""Structured meshes for the mechanical tests, written as gmsh 2.2 files with named groups (code_aster reads the names).
Edges W, E (first coordinate at start, end), S, N (second); points P00, P10, P11, P01."""
import numpy as np


def write(path, f, nx, ny, kind, gx=None, gy=None, extra=()):
    """f(s, t) -> x, y, z for s, t in [0, 1]. kind: tri3, quad4 or quad8. extra: (name, side, first cell, last cell) sub-edges."""
    q = 2 if kind == "quad8" else 1; gx = np.linspace(0, 1, nx+1) if gx is None else gx; gy = np.linspace(0, 1, ny+1) if gy is None else gy
    fine = lambda g: g if q == 1 else np.sort(np.r_[g, .5*(g[1:]+g[:-1])]); S, Tt = fine(gx), fine(gy); ids, xyz = {}, []
    for i, s in enumerate(S):
        for j, t in enumerate(Tt):
            if q == 2 and i % 2 and j % 2: continue
            ids[i, j] = len(xyz)+1; xyz.append(f(s, t))
    names = ["BODY", "W", "E", "S", "N", "P00", "P10", "P11", "P01"]+[e[0] for e in extra]; el = []; n = lambda i, j: ids[i, j]
    for a in range(nx):
        for b in range(ny):
            i, j = q*a, q*b
            if q == 1:
                c = [n(i, j), n(i+1, j), n(i+1, j+1), n(i, j+1)]
                if kind == "quad4": el.append((3, 1, c)); continue
                el += [(2, 1, [c[0], c[1], c[2]]), (2, 1, [c[0], c[2], c[3]])] if (a+b) % 2 else [(2, 1, [c[0], c[1], c[3]]), (2, 1, [c[1], c[2], c[3]])]
            else: el.append((16, 1, [n(i, j), n(i+2, j), n(i+2, j+2), n(i, j+2), n(i+1, j), n(i+2, j+1), n(i+1, j+2), n(i, j+1)]))
    I, J = q*nx, q*ny; line = lambda p: (8 if q == 2 else 1, p)
    def edge(side, k): m = q*k; at = dict(W=lambda z: n(0, z), E=lambda z: n(I, z), S=lambda z: n(z, 0), N=lambda z: n(z, J))[side]; return [at(m), at(m+q)]+([at(m+1)] if q == 2 else [])
    for g, side, m in ((2, "W", ny), (3, "E", ny), (4, "S", nx), (5, "N", nx)): el += [(8 if q == 2 else 1, g, edge(side, k)) for k in range(m)]
    for r, (nm, side, a, b) in enumerate(extra): el += [(8 if q == 2 else 1, 10+r, edge(side, k)) for k in range(a, b)]
    for g, p in ((6, (0, 0)), (7, (I, 0)), (8, (I, J)), (9, (0, J))): el.append((15, g, [n(*p)]))
    dim = lambda k: 2 if k == 1 else 0 if 6 <= k <= 9 else 1
    with open(path, "w") as o:
        o.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n%d\n" % len(names)); [o.write(f'{dim(k)} {k} "{s}"\n') for k, s in enumerate(names, 1)]; o.write("$EndPhysicalNames\n$Nodes\n%d\n" % len(xyz)); [o.write("%d %.16g %.16g %.16g\n" % (k, *p)) for k, p in enumerate(xyz, 1)]
        o.write("$EndNodes\n$Elements\n%d\n" % len(el)); [o.write("%d %d 2 %d %d %s\n" % (k, t, g, g, " ".join(map(str, c)))) for k, (t, g, c) in enumerate(el, 1)]; o.write("$EndElements\n")


def to_mail(src, dst):
    """gmsh 2.2 file from write() to the native code_aster format with 2D coordinates."""
    L = open(src).read().split("\n"); g = lambda k: L.index(k)+1; n = int(L[g("$PhysicalNames")]); names = dict((int(a.split()[1]), a.split()[2].strip('"')) for a in L[g("$PhysicalNames")+1:g("$PhysicalNames")+1+n]); k = g("$Nodes"); nn = int(L[k]); X = [a.split() for a in L[k+1:k+1+nn]]; k = g("$Elements"); E = [list(map(int, a.split())) for a in L[k+1:k+1+int(L[k])]]; ty = {16: "QUAD8", 8: "SEG3", 15: "POI1"}
    with open(dst, "w") as o:
        o.write("TITRE\nmesh\nFINSF\nCOOR_2D\n"); [o.write(f"N{a[0]} {a[1]} {a[2]}\n") for a in X]; o.write("FINSF\n")
        for t, nm in ty.items(): o.write(nm+"\n"); [o.write(f"M{e[0]} "+" ".join(f"N{c}" for c in e[5:])+"\n") for e in E if e[1] == t]; o.write("FINSF\n")
        for r, nm in names.items():
            m = [f"M{e[0]}" for e in E if e[3] == r]
            if m: o.write(f"GROUP_MA NOM={nm}\n"); [o.write(" ".join(m[i:i+8])+"\n") for i in range(0, len(m), 8)]; o.write("FINSF\n")
        o.write("FIN\n")
