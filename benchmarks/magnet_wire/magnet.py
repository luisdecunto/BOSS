"""A wire (radius 1, current 1) next to a thick block of iron that fills y < 0; field in the plane, vacuum permeability 1. Mesh, exact solution and judging, shared by the tools.
Exact: the iron acts on the outside like a second wire, its mirror image, with k = (mu-1)/(mu+1) times the current (method of images)."""
import json
import numpy as np
FAR = 300.; CASES = [(d, mu) for d in (1.25, 2., 4.) for mu in (3., 1000.)]                  # distance wire centre - iron, permeability of the iron
K = lambda mu: (mu-1)/(mu+1)
force = lambda d, mu: K(mu)/(4*np.pi*d)                                                    # pull towards the iron, per length of wire
def field(x, y, d, mu):                                                                    # Bx, By
    def line(c, yc): X, Y = x, y-yc; r2 = np.maximum(X*X+Y*Y, 1e-30); q = np.where(r2 < 1, 1, 1/np.maximum(r2, 1)) if yc > 0 else 1/r2; return -c*Y*q/(2*np.pi), c*X*q/(2*np.pi)
    a, b = line(1., d), line(K(mu), -d); g = line(2*mu/(mu+1), d); return tuple(np.where(y > 0, a[i]+b[i], g[i]) for i in (0, 1))
def mesh(d, name, f=1.):
    """half plane x > 0; tags: 1 air, 2 wire, 3 iron; lines 1 far away, 2 symmetry; cells with curved sides"""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; big = o.addDisk(0, 0, 0, FAR, FAR); wire = o.addDisk(0, d, 0, 1, 1); low = o.addRectangle(0, -FAR-1, 0, FAR+1, FAR+1); right = o.addRectangle(0, -FAR-1, 0, FAR+1, 2*FAR+2); half, _ = o.intersect([(2, big), (2, wire)], [(2, right)], removeTool=True); o.synchronize()
    o.fragment(half+[(2, low)], []); o.synchronize(); S = {}
    for _, s in gmsh.model.getEntities(2):
        x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(2, s); S.setdefault(2 if x1 < 1.1 else 3 if y1 < .5 else 1, []).append((s, x1, y1))
    waste = [q[0] for q in S[3] if q[1] > FAR+.5]; gone = [(2, a) for a in waste]; gone and o.remove(gone, recursive=True); o.synchronize()
    for k, v in S.items(): gmsh.model.addPhysicalGroup(2, [q[0] for q in v if q[0] not in waste], k)
    L = {1: [], 2: []}
    for _, l in gmsh.model.getEntities(1):
        x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, l)
        if x1 < 1e-3: L[2].append(l)
        elif max(abs(y0), abs(y1)) > FAR-1: L[1].append(l)
    for k, v in L.items(): gmsh.model.addPhysicalGroup(1, v, k)
    F = gmsh.model.mesh.field; F.add("MathEval", 1); F.setString(1, "F", f"{f}*(.12+.2*Max(Sqrt(x^2+(y-{d})^2)-1, 0)*Min(1, .3+Abs(y)/{d}))"); F.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.write(name); return gmsh
def line_points(d): x = np.r_[0, np.geomspace(.01, 60, 1500)]; return x, np.full(len(x), (d-1)/2)       # a line in the gap between wire and iron
def stress(x, bx, by): f = (by**2-bx**2)/2; return float(2*(((f[1:]+f[:-1])/2*np.diff(x)).sum()+f[-1]*x[-1]))             # Maxwell stress on that line, both halves: the pull on the iron; beyond x = 60 it falls with 1/x**2
def judge(rows, wall, unknowns):
    """rows: d, mu, pull on the wire (current x field), pull on the iron (stress on the line), Bx, By on the line"""
    out = []
    for r in rows:
        x, y = line_points(r["d"]); ex = force(r["d"], r["mu"]); bx, by = field(x, y, r["d"], r["mu"]); s = np.hypot(bx, by); e = np.hypot(np.array(r.pop("bx"))-bx, np.array(r.pop("by"))-by); r.update(exact=ex, wire_error=r["wire"]/ex-1, iron_error=r["iron"]/ex-1, field_error=float(e.max()/s.max())); out.append(r); print("RESULT", {k: float(f"{v:.6g}") for k, v in r.items()})
    json.dump(dict(rows=out, wire_error=max(abs(r["wire_error"]) for r in out), iron_error=max(abs(r["iron_error"]) for r in out), field_error=max(r["field_error"] for r in out), unknowns=unknowns, wall=wall), open("magnet.json", "w"), indent=1, default=float)
