"""Write generated.tex (tables, numbers, one section per benchmark) from the case files and stored results, then build report.pdf."""
import os, re, subprocess, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, R+"/report"]; import bloss, figures
NAME = dict(fenicsx="FEniCSx", getfem="GetFEM", code_aster=r"code\_aster", openfoam="OpenFOAM", mfem="MFEM", precice="preCICE", aphros="Aphros", lammps="LAMMPS", chrono="Chrono", calculix="CalculiX"); AREAS = ["Flow and heat", "Turbulence", "Free surfaces", "Grains", "Complex liquids", "Fluid and structure together", "Structures", "Metals and cracks", "Contact", "Electromagnetics", "Coupling of tools", "Performance", "Against experiments"]
KIND = {"exact": "exact solution", "published calculation": "published calculation", "experiment": "experiment", "other tool": "another tool"}; FIG = {"impact_wilkins1973", "dambreak_martin1952", "bubble_bhaga1981", "thread_anna2001", "beam_bending"}
def tex(s):
    s = str(s).replace("\\", "/")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("^", r"\^{}"), ("$", r"\$"), ("{}{", "{")): s = s.replace(a, b) if a != "{}{" else s
    s = re.sub(r"(\d) \\%", r"\1\,\\%", s); s = re.sub(r"\b1e(\d)\b", r"$10^\1$", s); s = re.sub(r"(?<![\w.])-(?=\d)", r"$-$", s); return s.replace("cm3", r"cm\textsuperscript{3}").replace("m\\^{}0.5", r"$\sqrt{\mathrm{m}}$").replace(" x ", r" $\times$ ")
def spent(c, t, text):                                       # mesh size, time and memory as measured by "bloss.py time"; where that has not been done, the text of case.yaml
    w, z = bloss.cost(c, t) or {}, bloss.size(c, t); s = w.get("wall")
    return text if not s or w.get("about") or not z else f"{z[0]:,.0f} {z[1]}, "+("under 1 s" if s < 1 else f"{s:.0f} s" if s < 90 else f"{s/60:.0f} min" if s < 5400 else f"{s/3600:.1f} h")+f", {max(w['memory'], .1):.1f} GB"
def num(v):
    if v is None: return "--"
    if isinstance(v, list): return f"{num(v[0])} to {num(v[1])}"
    s = f"{v:.4g}" if abs(v) < 1e4 and abs(v) >= 1e-3 else f"{v:.4g}" if v == 0 else f"{v:.3e}"; m = re.fullmatch(r"(-?[\d.]+)e([+-]\d+)", s); return rf"${m[1]}\cdot10^{{{int(m[2])}}}$" if m else s
def pct(d, signed=True):
    a = abs(100*d)
    if a == 0: return "inside" if signed else r"0\,\%"
    if a < 1e-3: return rf"$<$0.001\,\%"
    s = f"{a:.2g}" if a < 9.95 else f"{a:.0f}"; return (("$+$" if d > 0 else "$-$") if signed else "")+s+r"\,\%"
def moves(c, k):
    """two cells of the table: how far the number moves on a coarser and on a finer grid"""
    q = [bloss.moved(c, k, l) for l in ("coarser", "finer")]; lim = bloss.LIMIT[k.get("compared_with", c["compared_with"])]; best = q[1] or q[0]
    if best: mv["n"] += 1; mv["cases"].add(c["id"]); mv["far"] += best["moves"] > lim; mv["fine"] += q[1] is not None
    return " & ".join("--" if not p else rf"\textbf{{{pct(p['moves'], False)}}}" if p["moves"] > lim else pct(p["moves"], False) for p in q)
mv = dict(n=0, far=0, fine=0, cases=set())
figures.all_figures(); assert subprocess.call([sys.executable, R+"/report/coverage.py"]) == 0; C = sorted((bloss.load(x) for x in bloss.cases()), key=lambda c: (AREAS.index(c["area"]), c["id"])); out, tot, summ, per = [], dict(ok=0, no=0, miss=0), [], {}
for c in C:
    E = [(k, bloss.evaluate(c, k)) for k in c["checks"]]
    for k, e in E:
        tot["ok" if e["ok"] else "miss" if e["ok"] is None else "no"] += 1; p = per.setdefault(k["tool"], dict(cases=set(), ok=0, n=0, fail=0)); p["cases"].add(c["id"])
        if e["ok"] is not None: p["n"] += 1; p["ok"] += e["ok"]
    for t in c["runs"]: per.setdefault(t, dict(cases=set(), ok=0, n=0, fail=0))["cases"].add(c["id"])
    for f in c.get("failures", []): per[f["tool"]]["fail"] += 1
    good = [e for _, e in E if e["ok"] is not None]; w = max((abs(e["diff"]) for e in good), default=0); no = sum(not e["ok"] for e in good); summ.append(rf"\hyperref[sec:{c['id']}]{{{tex(c['title'])}}} & {', '.join(NAME[t] for t in c['runs'])} & {KIND[c['compared_with']]} & {pct(w, False)} & {len(good)-no}/{len(good)}{' *' if c.get('failures') else ''} \\")
    s = [rf"\needspace{{{min(len(E)+15, 34)}\baselineskip}}\subsection{{{tex(c['title'])}}}\label{{sec:{c['id']}}}", tex(c["about"])+r"\par\smallskip", rf"\textbf{{Checked against:}} {KIND[c['compared_with']]}"+(rf" \citep{{{','.join(c['references'])}}}" if c["references"] else "")+r".\par\medskip", r"\noindent\begin{tabularx}{\linewidth}{@{}Xlrrr@{\enspace}lrr@{}}\toprule & & & & & & \multicolumn{2}{c@{}}{Moves on a grid} \\ Quantity & Tool & Result & Reference & Difference & & coarser & finer \\ \midrule"]
    for k, e in E:
        v = "" if "error" in k else num(e["value"]); ref = "" if "error" in k else num(e["reference"]); s.append(rf"{tex(k['quantity'])} & {NAME[k['tool']]} & {v} & {ref} & {'--' if e['diff'] is None else pct(e['diff']) if 'error' not in k or e['diff'] < 0 else pct(e['diff'], False)} & {r'\agree' if e['ok'] else r'not run' if e['ok'] is None else r'\outside'} & {moves(c, k)} \\")
    s.append(r"\bottomrule\end{tabularx}\par\smallskip"); src = list(dict.fromkeys(str(k["source"]) for k in c["checks"])); s.append(r"{\footnotesize\color{muted}Reference values: "+tex("; ".join(src))+r".\par}")
    G_ = {l: dict((k["tool"], q["grid"]) for k, _ in E for q in [bloss.moved(c, k, l)] if q) for l in ("coarser", "finer")}; s.append(r"{\footnotesize\color{muted}"+(" ".join(f"{l.capitalize()} grid: "+"; ".join(f"{NAME[t]} {tex(v)}" for t, v in g.items())+"." for l, g in G_.items() if g) or "Not tried on another grid yet.")+r"\par}")
    if c["id"] in FIG: s.append(rf"\begin{{center}}\includegraphics{{figures/{c['id']}.pdf}}\end{{center}}")
    M = sorted(f for f in os.listdir(f"{R}/benchmarks/{c['id']}/media") if f.endswith(".png")) if os.path.isdir(f"{R}/benchmarks/{c['id']}/media") else []
    for f in M: vid = f[:-4]+".mp4"; s.append(rf"\begin{{center}}\includegraphics[width=.86\linewidth,height=52mm,keepaspectratio]{{../benchmarks/{c['id']}/media/{f}}}"+(rf"\\{{\footnotesize\color{{muted}}Video: {tex('benchmarks/'+c['id']+'/media/'+vid)}}}" if os.path.exists(f"{R}/benchmarks/{c['id']}/media/{vid}") else "")+r"\end{center}")
    if c.get("input_from"): s.append(rf"\textbf{{Input data also from:}} \citet{{{','.join(c['input_from'])}}}.\par")
    s.append(r"\textbf{Cost:} "+"; ".join(f"{NAME[t]}: {tex(spent(c['id'], t, q['cost']))}" for t, q in c["runs"].items())+r".\par")
    E = bloss.tradeoff(c["id"]); few = lambda v: (f"{v:.2g}" if v < 9.5 else f"{v:.0f}")+" s"; off = lambda v: r"under $10^{-4}$" if v < 1e-6 else (r"$%s\cdot10^{%d}$" % (f"{100*v:.1e}".split("e")[0], int(f"{100*v:.1e}".split("e")[1])) if v < 1e-5 else f"{100*v:.2g}")
    if E: s.append(r"\textbf{Largest error against time, on each mesh:} "+"; ".join(f"{NAME[t]}: "+", ".join(rf"{off(q['error'])}\,\% in {few(q['wall'])}" for q in v) for t, v in E.items())+r".\par")
    if c.get("failures"): s.append(r"\textbf{What failed}\begin{itemize}"+"".join(rf"\item {NAME[f['tool']]}: {tex(f['what'])}" for f in c["failures"])+r"\end{itemize}")
    if c.get("notes"): s.append(r"\textbf{Keep in mind}\begin{itemize}"+"".join(rf"\item {tex(n)}" for n in c["notes"])+r"\end{itemize}")
    out.append((c["area"], "\n".join(s)))
miss = {q: sum(e["ok"] is False for c in C for k in c["checks"] if k.get("compared_with", c["compared_with"]) == q for e in [bloss.evaluate(c, k)]) for q in ("exact", "published calculation")}; num_ = {q: sum(k.get("compared_with", c["compared_with"]) == q for c in C for k in c["checks"]) for q in miss}
g = open(R+"/report/generated.tex", "w"); nf = sum(len(c.get("failures", [])) for c in C); kinds = {k: sum(c["compared_with"] == k for c in C) for k in KIND}
for k, v in dict(nCases=len(C), nTools=len(per), nOk=tot["ok"], nOut=tot["no"], nPubOut=miss["published calculation"], nPubN=num_["published calculation"], nExOut=miss["exact"], nExN=num_["exact"], nChecks=tot["ok"]+tot["no"], nFail=nf, nExact=kinds["exact"], nPub=kinds["published calculation"], nExp=kinds["experiment"], nOther=kinds["other tool"], nGrid=mv["n"], nGridFar=mv["far"], nGridCases=len(mv["cases"]), nGridFine=mv["fine"]).items(): g.write(rf"\newcommand{{\{k}}}{{{v}}}"+"\n")
g.write("\\newcommand{\\summaryrows}{"+"\n".join(summ)+"}\n\\newcommand{\\toolrows}{"+"\n".join(rf"{NAME[t]} & {len(p['cases'])} & {p['ok']} of {p['n']} & {p['fail']} \\" for t, p in sorted(per.items(), key=lambda q: -len(q[1]["cases"])))+"}\n\\newcommand{\\benchmarks}{\n")
last = None
for a, s in out:
    n = int(re.search(r"needspace\{(\d+)", s)[1])+6          # keep the title of a section together with its first benchmark
    g.write((rf"\needspace{{{n}\baselineskip}}\section{{{a}}}"+"\n" if a != last else "")+(re.sub(r"^\\needspace\{\d+\\baselineskip\}", "", s) if a != last else s)+"\n\n"); last = a          # the second needspace would leave the title alone on a page
g.write("}\n"); g.close(); print("checks", tot, "failures", nf); sys.exit(subprocess.call(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-quiet", "report.tex"], cwd=R+"/report"))
