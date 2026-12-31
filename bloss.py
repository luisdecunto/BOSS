#!/usr/bin/env python3
"""BLOSS: run and check the benchmarks.

python bloss.py list                       all benchmarks and their state
python bloss.py install [CASE ...]         create the environments that these benchmarks need (none given: all)
python bloss.py run CASE [TOOL] [--keep]   run a benchmark in work/CASE/TOOL (--keep: copy the results into the repository); several: run CASE/TOOL CASE ...
python bloss.py check [CASE] [--work]      compare the stored results (or the last run in work/) with the reference values
python bloss.py same [CASE]                compare the last run in work/ with the stored results: does this machine give the same numbers?
python bloss.py refine [CASE ...]          run on the coarser grid of benchmarks/grids.yaml and store how far the numbers move (--finer: the finer one of grids_finer.yaml; --show: only print what is stored; --again: only read the last runs)
python bloss.py time [CASE ...]             run one benchmark after the other and store how long it takes and how much memory (--show: only print; --under=N: skip those that took more than N seconds last time; --coarser, --finer: on the other grids)
python bloss.py merge FILE ...             add the results that refine wrote to work/new_grids.json on other machines
python bloss.py merge-times FILE ...       add the times that GitHub measured (workflows/times.yml)
python bloss.py media [CASE]               draw the pictures and videos of the last run in work/
python bloss.py report                     write the tables and figures of the PDF, then build it

Needs Python 3.10+, PyYAML, NumPy; the report also needs Matplotlib and LaTeX. Tools are started as set in tools.yaml (tools.local.yaml overrides it).
"""
import json, os, re, shutil, signal, subprocess, sys, time
import numpy as np, yaml
ROOT = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(ROOT, "benchmarks")
LIMIT = {"exact": .01, "other tool": .01, "published calculation": .05, "experiment": .10}      # one rule for all cases: largest difference that counts as agreement


def load(case):
    c = yaml.safe_load(open(f"{B}/{case}/case.yaml", encoding="utf-8")); c["id"] = case; assert c["compared_with"] in LIMIT, (case, c["compared_with"]); assert all(isinstance(n, str) for n in c.get("notes", [])+[f["what"] for f in c.get("failures", [])]), f"{case}: put a note that contains a colon in quotes"; return c
def cases(): return sorted(d for d in os.listdir(B) if os.path.exists(f"{B}/{d}/case.yaml"))
def tools():
    t = {}
    for f in ("tools.yaml", "tools.local.yaml"):
        if os.path.exists(f"{ROOT}/{f}"): t.update(yaml.safe_load(open(f"{ROOT}/{f}")) or {})
    return {k: v.replace("../../../envs/", ROOT+"/envs/") for k, v in t.items()}          # the start scripts are found from every folder


def pairs(names):
    """CASE and CASE/TOOL to a list of (case, tool)."""
    out = []
    for n in names or cases():
        c, _, t = n.partition("/"); q = list(load(c)["runs"]); assert not t or t in q, f"{c} has no tool {t}, only {', '.join(q)}"; out += [(c, t)] if t else [(c, k) for k in q]
    return out


def install(names):
    """Every tool that the steps use, also borrowed ones. Environments that exist are left alone."""
    need, T, bad = set(), tools(), []
    for c, t in pairs(names):
        for step in load(c)["runs"][t]["steps"]:
            for s in step["together"] if isinstance(step, dict) and "together" in step else [step]: need.add(next(iter(s)) if isinstance(s, dict) else t)
    have = {os.path.basename(e) for e in json.loads(subprocess.run(["micromamba", "env", "list", "--json"], capture_output=True, text=True, check=True).stdout)["envs"]}; todo = {}
    for t in sorted(need):
        m = re.match(r"micromamba run -n bloss-(\S+)", T[t]); built = t in ("aphros", "laghos")
        if not m: print(f"{t}: has its own start command in tools.local.yaml, nothing to install"); continue
        if m[1] != "laghos" and f"bloss-{m[1]}" not in have: todo[m[1]] = ["micromamba", "create", "-y", "-q", "-f", f"{ROOT}/envs/{m[1]}.yml"]
        if built and not os.path.exists(os.path.join(os.environ.get(t.upper()+"_HOME", os.path.expanduser("~/"+t)), "ap.mfer" if t == "aphros" else "src/laghos")): todo["build "+t] = ["bash", f"{ROOT}/envs/{t}.sh"]+([os.environ[t.upper()+"_HOME"]] if t.upper()+"_HOME" in os.environ else [])
    for k, cmd in sorted(todo.items(), key=lambda q: q[0].startswith("build")):
        start = time.time(); print(f"{k}: {' '.join(cmd)}", flush=True); code = subprocess.call(cmd)
        if code and not k.startswith("build"): print("  failed, once more in 30 s (downloads break off now and then)", flush=True); time.sleep(30); code = subprocess.call(cmd)
        print(f"  {'done' if code == 0 else 'FAILED'} in {time.time()-start:.0f} s", flush=True); bad += [k]*(code != 0)
    print("everything is installed" if not bad else "failed: "+", ".join(bad)); return not bad


def evaluate(c, chk, work=False):
    """Value of one check, its difference from the reference, and whether it counts as agreement."""
    def r(name, tool=chk["tool"]): return json.load(open(f"{ROOT}/{work if isinstance(work, str) else 'work'}/{c['id']}/{tool}/{name}.json" if work and not (isinstance(work, str) and tool != chk["tool"]) else f"{B}/{c['id']}/{tool}/results/{name}.json"))
    ev = lambda x: float(eval(x, {"r": r, "np": np})) if isinstance(x, str) else x          # value and reference may be short expressions on the result files
    try: v = ev(chk["value"]); ref = ev(chk.get("reference"))
    except (FileNotFoundError, KeyError, TypeError, IndexError): return dict(value=None, reference=None, diff=None, ok=None)      # shown as MISSING
    kind = chk.get("compared_with", c["compared_with"]); lim = LIMIT[kind]
    if "error" in chk: diff = v                                             # the value itself is already a relative error
    elif isinstance(ref, list):                                # a published range: zero inside, else distance to the nearest end
        lo, hi = ref; diff = 0. if lo <= v <= hi else (v-hi)/hi if v > hi else (v-lo)/lo
    else: diff = v/ref-1
    return dict(value=v, reference=ref, diff=diff, ok=bool(abs(diff) <= lim), limit=lim, kind=kind)


def swapped(x, sw):
    """Replaces text in steps, checks and lists, all pairs at once (so that a -> b, b -> c does not turn a into c)."""
    if isinstance(x, dict): return {k: swapped(v, sw) for k, v in x.items()}
    if isinstance(x, list): return [swapped(v, sw) for v in x]
    return re.sub("|".join(re.escape(k) for k in sorted(sw, key=len, reverse=True)), lambda m: sw[m[0]], x) if isinstance(x, str) else x


def refine(names, show=False, again=False, finer=False):
    """How much does each checked number depend on the grid? Every benchmark has a coarser grid (grids.yaml) and a finer one (grids_finer.yaml, with --finer) next to the stored one.
    Stored in benchmarks/CASE/grid.json as parts of the number itself: {tool: {grid, checks, finer: {grid, checks}}}. work/new_grids.json holds only what this machine did, for --merge. again: only read the last runs again."""
    G = yaml.safe_load(open(B+("/grids_finer.yaml" if finer else "/grids.yaml"), encoding="utf-8")); N = dict(settled=0, moves=0, failed=0, rejected=0); W = "work/finer" if finer else "work/grid"; new = f"{ROOT}/work/new_grids.json"
    for case, tool in pairs(names):
        g = G.get(f"{case}/{tool}")
        if not g: continue
        c = load(case); sw = {str(k): str(v) for k, v in g["swap"].items()}; K = [k for k in c["checks"] if k["tool"] == tool]; value = lambda k, work=False: evaluate(c, dict(k, reference=None, error=True), work)["value"]
        if not show:
            if not g.get("stored") and not again and not run(case, tool, grid=sw, to=W, part=g.get("only")): print(f"  FAILED   {case}/{tool} on the other grid"); N["failed"] += 1; continue
            if not K: continue                                       # only a reference for another tool
            q = {}
            for k in K:
                a, b = value(k), value(dict(k, value=swapped(k["value"], sw)), False if g.get("stored") else W)
                if None not in (a, b) and np.isfinite(b): q[check_name(k)] = dict(stored=a, other=b, moves=abs(b-a)/(1 if "error" in k else abs(a) or 1))
            for n_ in [n_ for n_, v in q.items() if v["moves"] > .5]: print(f"  REJECTED {case+'/'+tool:<36} {n_[:52]:<53} {q[n_]['stored']:.4g} became {q[n_]['other']:.4g}: the other run looks broken, look at its log"); N["rejected"] += 1; del q[n_]
            if not q: print(f"  FAILED   {case}/{tool}: no numbers on the other grid"); N["failed"] += 1; continue
            e = dict(grid=g["grid"], checks=q); merge({case: {tool: dict(finer=e) if finer else e}}); os.makedirs(ROOT+"/work", exist_ok=True); L = json.load(open(new)) if os.path.exists(new) else []; L.append({case: {tool: dict(finer=e) if finer else e}}); json.dump(L, open(new, "w"))
        for k in K:
            q = moved(c, k, "finer" if finer else "coarser")
            if q: lim = LIMIT[k.get("compared_with", c["compared_with"])]; w = "settled" if q["moves"] <= lim else "moves"; N[w] += 1; print(f"  {w:<8} {case+'/'+tool:<36} {k['quantity'][:52]:<53} moves {100*q['moves']:.2g} % (limit {100*lim:g} %), {q['grid']}", flush=True)
    print("\n"+", ".join(f"{v} {k}" for k, v in N.items())+"   (settled: moves by less than its limit)"); return N


def size(case, tool, folder=None):
    """Mesh size of a run: the one under size in case.yaml if there is one, else the largest number of unknowns (or cells, for tools that count cells) in its results, else the one written in case.yaml under cost. (number, unit) or None. folder: of a run on another grid, then only its results count"""
    import glob
    q = load(case)["runs"][tool]; best = {}
    if "size" in q and not folder: n, u = q["size"].split(); return int(n), u
    def look(x):
        if isinstance(x, dict):
            for k, v in x.items():
                u = {"unknowns": "unknowns", "dofs": "unknowns", "cells": "cells"}.get(k)
                if u and isinstance(v, (int, float)): best[u] = max(best.get(u, 0), int(v))
                else: look(v)
        elif isinstance(x, list): [look(v) for v in x[:400]]
    for f in glob.glob((folder or f"{B}/{case}/{tool}/results")+"/*.json"): look(json.load(open(f)))
    said = [] if folder else [(float(m[1])*(1000 if m[2] else 1), m[3]) for m in re.finditer(r"([\d.]+)(k?) (unknowns|cells|grains|nodes)", q["cost"])]
    if folder and "size" in q: return None
    if tool in ("openfoam", "aphros") and "cells" in best: return best["cells"], "cells"
    return (best["unknowns"], "unknowns") if "unknowns" in best else tuple(max(said)) if said else (best["cells"], "cells") if "cells" in best else None


def cost(case, tool):
    f = f"{B}/{case}/cost.json"; return json.load(open(f)).get(tool) if os.path.exists(f) else None


def timing(names, show=False, under=None, level=None):
    """One run at a time, on one machine that does nothing else. Runs of less than a minute are done twice and the faster one counts, because the first one may have to compile or load the programs. The numbers must be the stored ones, else the time is not used.
    level: coarser or finer, for the runs on the other grids (benchmarks/grids*.yaml). under: skip benchmarks whose stored run takes longer than this many seconds."""
    G = yaml.safe_load(open(B+("/grids_finer.yaml" if level == "finer" else "/grids.yaml"), encoding="utf-8")) if level else {}
    for case, tool in pairs(names):
        c, old = load(case), cost(case, tool); g = G.get(f"{case}/{tool}")
        if level and (not g or g.get("stored")) or under and (old or {}).get("wall", under+1 if level else 0) > under: continue
        if not show:
            e, sw, W = {}, {str(k): str(v) for k, v in g["swap"].items()} if g else None, f"{ROOT}/work/time/{case}/{tool}"
            most = float(os.environ.get("MAX_LOAD", 1.5))
            if os.getloadavg()[0] > most: print("  this machine is busy, waiting", flush=True)
            while os.getloadavg()[0] > most: time.sleep(5)
            for n in (1, 2):
                q = {}
                if (n == 1 or e and e["wall"] < 60) and run(case, tool, grid=sw, to="work/time", cost=q) and (not e or q["wall"] < e["wall"]): e = q
            bad, z = [], None
            for k in (k for k in c["checks"] if k["tool"] == tool):
                lim = LIMIT[k.get("compared_with", c["compared_with"])]
                if level: m = moved(c, k, level); b = evaluate(c, dict(k, value=swapped(k["value"], sw), reference=None, error=True), "work/time")["value"]; off = m and (b is None or abs(b-m["other"])/(1 if "error" in k else abs(m["other"]) or 1) > .1*lim)
                else: a, b = evaluate(c, k), evaluate(c, k, "work/time"); off = b["value"] is None or abs(b["diff"]-a["diff"]) > .1*lim
                if off: bad.append(k["quantity"])
            if e: z = size(case, tool, W if level else None)
            shutil.rmtree(W, ignore_errors=True)
            if not e or bad: print(f"  NOT USED {case}/{tool}: {'it stopped' if not e else 'other numbers: '+', '.join(bad)}", flush=True); continue
            f = f"{B}/{case}/cost.json"; J = json.load(open(f)) if os.path.exists(f) else {}; e = dict(wall=float(f"{e['wall']:.3g}"), cpu=float(f"{e['cpu']:.3g}"), memory=float(f"{e['memory']:.3g}"), machine=machine(), date=time.strftime("%Y-%m-%d"))
            if level: J.setdefault(tool, {})[level] = dict(e, **({"size": z} if z else {}))
            else: J[tool] = dict({k: v for k, v in J.get(tool, {}).items() if k in ("coarser", "finer")}, **e)
            json.dump(J, open(f, "w"), indent=1)
        q = cost(case, tool); q = (q or {}).get(level) if level else q; s = (q or {}).get("size") if level else size(case, tool); print(f"  {case+'/'+tool:<36} {level or '':<8} {f'{s[0]:,.0f} {s[1]}' if s else '?':<20} "+(f"{q['wall']:8.1f} s   "+("noted by hand, not measured alone" if q.get("about") else f"processor {q['cpu']:8.1f} s   {q['memory']:.2f} GB") if q and "wall" in q else "not measured"), flush=True)


def machine():
    m = re.search(r"model name\s*:\s*(.*)", open("/proc/cpuinfo").read()) if os.path.exists("/proc/cpuinfo") else None; return f"{m[1] if m else 'unknown processor'}, {os.cpu_count()} cores"


def check_name(k): return k["quantity"]+(" / "+k["compared_with"] if "compared_with" in k else "")          # the same number can be compared with two things


def merge(new):
    for case, T in new.items():
        f = f"{B}/{case}/grid.json"; J = json.load(open(f)) if os.path.exists(f) else {}
        for t, e in T.items():                                       # numbers that the new run did not repeat are kept
            old = J.get(t, {}); new_ = {**old, **e}
            if "checks" in e: new_["checks"] = {**old.get("checks", {}), **e["checks"]}
            if "finer" in e: new_["finer"] = {**e["finer"], "checks": {**old.get("finer", {}).get("checks", {}), **e["finer"]["checks"]}}
            J[t] = new_
        json.dump(J, open(f, "w"), indent=1)


def moved(c, k, level):
    """How far a checked number moves on the coarser or finer grid: {moves, grid, stored, other}, or None if that was not tried."""
    f = f"{B}/{c['id']}/grid.json"; J = json.load(open(f)).get(k["tool"], {}) if os.path.exists(f) else {}; J = J.get("finer", {}) if level == "finer" else J; q = J.get("checks", {}).get(check_name(k)); return dict(q, grid=J["grid"]) if q else None



def tradeoff(case):
    """Error against time: {tool: [{level, wall, size, error}, ...]} for each mesh with a measured time. error is the largest deviation from the reference over the numbers that are known on all of these meshes. Comparisons with experiments are left out, because there the mesh is seldom the main source of error."""
    c, out = load(case), {}
    for t in c["runs"]:
        w = cost(case, t) or {}; L = [l for l in ("coarser", "finer") if l in w]; K = []
        if not L or "wall" not in w: continue
        for k in c["checks"]:
            if k["tool"] != t or k.get("compared_with", c["compared_with"]) == "experiment": continue
            m, e = {l: moved(c, k, l) for l in L}, evaluate(c, k)
            if e["value"] is None or not all(m.values()): continue
            ref = e["reference"]; d = lambda v: abs(v) if "error" in k else max(1-v/ref[0], v/ref[1]-1, 0) if isinstance(ref, list) else abs(v/ref-1) if ref else abs(v); K.append({"stored": abs(e["diff"]), **{l: d(q["other"]) for l, q in m.items()}})
        if K: out[t] = sorted((dict(level=l, wall=q["wall"], size=q.get("size") if l != "stored" else size(case, t), error=max(k[l] for k in K)) for l, q in [("stored", w)]+[(l, w[l]) for l in L]), key=lambda q: q["wall"])
    return out


def run(case, only=None, keep=False, grid=None, to="work", cost=None, part=None):
    """part: only the steps that contain this text. cost: a dictionary that gets the time, processor time and memory of all steps"""
    c, T, ok = load(case), tools(), True
    for tool, q in c["runs"].items():
        if only and tool != only: continue
        if grid: q = swapped(q, grid)
        w = f"{ROOT}/{to}/{case}/{tool}"; shutil.rmtree(w, ignore_errors=True); shutil.copytree(f"{B}/{case}/{tool}", w, ignore=shutil.ignore_patterns("results"))
        for f in os.listdir(f"{B}/{case}"):
            if f.endswith(".py"): shutil.copy(f"{B}/{case}/{f}", w)
        env = dict(os.environ, BLOSS_LIB=f"{ROOT}/lib", BLOSS_DATA=f"{B}/{case}/data", BLOSS_OUT=w, HERE=w, OMP_NUM_THREADS="1", MPLBACKEND="Agg"); env.setdefault("UCX_TLS", "self,sm,tcp"); start = time.time()          # plain network only: on some cloud machines MPI picks a special network card and stops at the start
        log = open(w+"/run.log", "w"); use = dict(cpu=0., memory=0.)
        def go(step):
            t, cmd = next(iter(step.items())) if isinstance(step, dict) else (tool, step); print(f"[{case}/{tool}] {t}: {cmd}", flush=True)
            return subprocess.Popen(T[t].split()+["bash", "-c", cmd], cwd=w, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def wait(ps):                                        # if one of several stops with an error, the others may wait for it forever: end them too
            def poll(p):                                     # like p.poll(), but also adds up what the step has used
                if p.returncode is None:
                    pid, code, u = os.wait4(p.pid, os.WNOHANG)
                    if pid: p.returncode = os.waitstatus_to_exitcode(code); use["cpu"] += u.ru_utime+u.ru_stime; use["memory"] = max(use["memory"], u.ru_maxrss/2**20)
                return p.returncode
            try:
                while any([poll(p) is None for p in ps]):
                    if any(p.returncode for p in ps): time.sleep(5); [os.killpg(p.pid, signal.SIGTERM) for p in ps if poll(p) is None]; break
                    time.sleep(.05)
            except BaseException: [os.killpg(p.pid, signal.SIGTERM) for p in ps if p.poll() is None]; raise
            return [p.wait() for p in ps]
        for step in [s for s in q["steps"] if not part or part in str(s)]:
            ps = [go(s) for s in step["together"]] if isinstance(step, dict) and "together" in step else [go(step)]; codes = wait(ps)
            if any(codes) and not q.get("may_fail"): print(f"  stopped with code {codes}, see {w}/run.log"); ok = False; break
        else:
            use["wall"] = time.time()-start; print(f"  done in {use['wall']:.0f} s")
            if cost is not None: cost.update(use)
            if keep:
                import glob
                os.makedirs(f"{B}/{case}/{tool}/results", exist_ok=True)
                for pat in q["results"]:
                    for f in glob.glob(f"{w}/{pat}"): shutil.copy(f, f"{B}/{case}/{tool}/results/")
    return ok


def check(names, work=False):
    n = {True: 0, False: 0, None: 0}
    for case in names:
        c = load(case); print(f"\n{case}: {c['title']} [{c['compared_with']}]")
        for k in c["checks"]:
            e = evaluate(c, k, work); n[e["ok"]] += 1
            if e["value"] is None:
                if not work: print(f"  MISSING  {k['tool']:<11} {k['quantity']}")
                continue
            ref = "" if "error" in k else f" reference {e['reference']}"; print(f"  {'agrees ' if e['ok'] else 'OUTSIDE'}  {k['tool']:<11} {k['quantity']:<48} {e['value']:.6g}{ref}  ({e['diff']*100:+.3g} %)")
        for f in c.get("failures", []): print(f"  FAILED   {f['tool']:<11} {f['what']}")
    print(f"\n{n[True]} agree, {n[False]} outside the limit, {n[None]} without a result"); return n


def same(names):
    """Every checked value of the last run next to the stored one. The difference is counted in units of the reference, like in check()."""
    n = {"same": 0, "close": 0, "CHANGED": 0, "not run": 0}
    for case in names:
        c = load(case)
        for k in c["checks"]:
            a, b = evaluate(c, k), evaluate(c, k, True)
            if b["value"] is None: n["not run"] += 1; continue
            d = abs(b["diff"]-a["diff"]) if a["diff"] is not None else np.inf; if_ok = b["ok"] == a["ok"]; w = "same" if d < 1e-6 and if_ok else "close" if d < .1*b["limit"] and if_ok else "CHANGED"; n[w] += 1          # close: moved by less than a tenth of the limit
            if w != "same": print(f"  {w:<8}{case:<26} {k['tool']:<11} {k['quantity']:<48} {b['value']:.6g} stored {a['value']}  (moved by {d*100:.3g} %)")
    print("\n"+", ".join(f"{v} {k}" for k, v in n.items())+"   (same: to 0.0001 %; close: moved by less than a tenth of the limit)"); return n


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; o = set(sys.argv[1:])-set(a); cmd = a[0] if a else ""
    if cmd == "list":
        for x in cases(): c = load(x); print(f"{x:<28} {c['title']:<58} {', '.join(c['runs'])}")
    elif cmd == "install": sys.exit(0 if install(a[1:]) else 1)
    elif cmd == "run" and len(a) > 1:
        todo = [f"{a[1]}/{a[2]}"] if len(a) == 3 and a[2] not in cases() and "/" not in a[2] else a[1:]; ok = [run(c, t, "--keep" in o, part=next((x[7:] for x in o if x.startswith("--only=")), None)) for c, t in pairs(todo)]; sys.exit(0 if all(ok) else 1)
    elif cmd == "check": n = check(a[1:] or cases(), "--work" in o); sys.exit(0)
    elif cmd == "same": n = same(a[1:] or cases()); sys.exit(1 if n["CHANGED"] else 0)
    elif cmd == "refine": n = refine(a[1:], "--show" in o, "--again" in o, "--finer" in o); sys.exit(1 if n["failed"] else 0)
    elif cmd == "time": timing(a[1:], "--show" in o, next((float(x[8:]) for x in o if x.startswith("--under=")), None), "finer" if "--finer" in o else "coarser" if "--coarser" in o else None)
    elif cmd == "merge": [merge(q) for f in a[1:] for q in json.load(open(f))]
    elif cmd == "merge-times":                                  # times measured on GitHub (workflows/times.yml): {case/tool: entry}
        for f in a[1:]:
            for n, q in json.load(open(f)).items(): c_, t_ = n.split("/"); g = f"{B}/{c_}/cost.json"; J = json.load(open(g)) if os.path.exists(g) else {}; J[t_] = dict({k: v for k, v in J.get(t_, {}).items() if k in ("coarser", "finer")}, **dict(q, machine="GitHub: "+q["machine"])); json.dump(J, open(g, "w"), indent=1); print(n, q["wall"], "s")
    elif cmd == "media": q = subprocess.call(tools()["fenicsx"].split()+["python", f"{ROOT}/media/draw.py"]+a[1:]); subprocess.call([sys.executable, f"{ROOT}/media/gallery.py"]); sys.exit(q)
    elif cmd == "report": sys.exit(subprocess.call([sys.executable, f"{ROOT}/report/build.py"]))
    else: print(__doc__)
