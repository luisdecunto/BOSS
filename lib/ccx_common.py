"""CalculiX: write input files (the format of Abaqus), run ccx and read the results at the nodes."""
import json, os, subprocess, sys, time
import numpy as np
# order of the middle nodes: gmsh to CalculiX
ORDER = {5: range(8), 11: [0, 1, 2, 3, 4, 5, 6, 7, 9, 8], 17: [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15], 9: range(6), 16: range(8), 2: range(3), 3: range(4)}
FACES = {6: ((0, 1), (1, 2), (2, 0)), 8: ((0, 1), (1, 2), (2, 3), (3, 0))}          # sides of flat elements, by corners


def read_gmsh(name):
    """mesh in the format 2.2: coordinates and {group: (element type, nodes from 1)}"""
    L = open(name).read().split("\n"); g = {}; i = L.index("$PhysicalNames")+1 if "$PhysicalNames" in L else None
    if i:
        for l in L[i+1:i+1+int(L[i])]: d, n, s = l.split(maxsplit=2); g[int(d), int(n)] = s.strip('"')
    i = L.index("$Nodes")+1; X = np.array([l.split()[1:] for l in L[i+1:i+1+int(L[i])]], float); i = L.index("$Elements")+1; E = {}
    for l in L[i+1:i+1+int(L[i])]:
        q = list(map(int, l.split())); t, tag, n = q[1], q[3], q[3+q[2]:]; dim = {1: 1, 8: 1, 4: 3, 5: 3, 11: 3, 17: 3, 12: 3}.get(t, 2); E.setdefault(g.get((dim, tag), tag), (t, []))[1].append(n)
    return X, {k: (t, np.array(v)) for k, (t, v) in E.items()}


def lines(v, n=16): v = list(map(str, v)); return ",\n".join(", ".join(v[i:i+n]) for i in range(0, len(v), n))
def nodes(X): return "*NODE, NSET=ALL\n"+"\n".join("%d, %.12g, %.12g, %.12g" % (i+1, *p) for i, p in enumerate(X))+"\n"
def elements(kind, name, E, first=1): return f"*ELEMENT, TYPE={kind}, ELSET={name}\n"+"\n".join(lines([first+i, *e], 15) for i, e in enumerate(E))+"\n"
def nset(name, ids): return f"*NSET, NSET={name}\n{lines(sorted(set(map(int, ids))))}\n"
def side_of(E, edges):
    """(element, side) for edges given by their nodes; E: flat elements"""
    k = len(E[0]); c = {tuple(sorted((e[a], e[b]))): (i, s+1) for i, e in enumerate(E) for s, (a, b) in enumerate(FACES[k])}; return [c[tuple(sorted(q[:2]))] for q in edges]
def run(name, text):
    long = [w for l in text.split("\n") if l[:1] != "*" for w in l.replace(" ", "").split(",") if len(w) > 20 and "e" in w.lower()]; assert not long, f"ccx reads only 20 characters of a number and would lose the exponent of {long[0]}"
    open(name+".inp", "w").write(text); t = time.time(); p = subprocess.run(["ccx", "-i", name], capture_output=True, text=True); open(name+".log", "w").write(p.stdout+p.stderr); ok = "Job finished" in p.stdout; print(name, "finished" if ok else "STOPPED", "%.1f s" % (time.time()-t), flush=True)
    if not ok: print("\n".join(l for l in p.stdout.split("\n") if "ERROR" in l or "divergence" in l.lower())[-1500:])
    return ok
def read_frd(name):
    """list of results: dict(step time, name, values {node: [..]})"""
    out, cur = [], None
    for l in open(name+".frd"):
        if l.startswith("  100C"): t = float(l[12:24])
        elif l.startswith(" -4"): cur = dict(t=t, name=l.split()[1], v={}); out.append(cur)
        elif l.startswith(" -1") and cur is not None: cur["v"][int(l[3:13])] = [float(l[i:i+12]) for i in range(13, len(l.rstrip("\n")), 12)]
        elif l.startswith(" -3"): cur = None
    return out
def fields(name, field): return [(q["t"], np.array(list(q["v"])), np.array(list(q["v"].values()))) for q in read_frd(name) if q["name"] == field]
def save(name, **d): json.dump(d, open(name+".json", "w")); print("RESULT", name, {k: v for k, v in d.items() if not isinstance(v, (list, dict))}, flush=True)
def quad8(f, nx, ny):
    """cells of eight nodes from a map of the unit square: coordinates, cells, node number at (i, j) in half cells"""
    N, X = {}, []
    def node(i, j):
        if (i, j) not in N: X.append(f(i/2/nx, j/2/ny)); N[i, j] = len(X)
        return N[i, j]
    E = [[node(2*i+a, 2*j+b) for a, b in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))] for j in range(ny) for i in range(nx)]; return np.array(X, float), E, N
def edge_load(ids, total):
    """a load spread evenly along an edge of cells with middle nodes, as forces on the nodes"""
    n = (len(ids)-1)//2; w = np.zeros(len(ids))
    for k in range(n): w[2*k:2*k+3] += np.array([1, 4, 1])/6/n
    return list(zip(ids, total*w))
