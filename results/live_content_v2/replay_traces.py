"""Replay real live traces (.cache/trace_live/traces) through the OLD (commit a67fbef) and NEW content.py.

Per trace the original tool outputs are fed in order (call sequence held fixed); liveness comes
from a message list that grows with the text each variant would have sent (no compaction occurred
in these traces). Saving = sum (orig - sent) chars x later requests, over the analyst's (a5)
denominator: sum over requests of context chars (trace messages + 3144 system/spec chars).
Checks per fold: external round trip (reconstruct == original) and critical tokens of the original
present in sent + referenced output.  Usage: python3 -B replay_new.py [KEY_MIN ...]"""
import collections, glob, importlib.util, json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); SUB = os.path.abspath(os.path.join(HERE, "../.."))
sys.path[:0] = [SUB]
import content as new
from experiments.replay import critical_tokens
tmp = tempfile.mkdtemp()
src = subprocess.run(["git", "-C", SUB, "show", "a67fbef:content.py"], capture_output=True, text=True,
                     check=True).stdout
open(os.path.join(tmp, "content_old.py"), "w").write(src)
spec = importlib.util.spec_from_file_location("content_old", os.path.join(tmp, "content_old.py"))
old = importlib.util.module_from_spec(spec); sys.modules["content_old"] = old; spec.loader.exec_module(old)
DS = os.path.join(os.path.dirname(SUB), "Assignment2_COMP_580/assignment2/datasets")
tid_ds = {f[:-5]: d for d in os.listdir(DS) if os.path.isdir(os.path.join(DS, d, "env/incoming"))
          for f in os.listdir(os.path.join(DS, d, "env/incoming"))}

def calls_outputs(t):
    msgs = t["messages"]; orig = {o["k"]: o["output"] for o in t["originals"]}
    pending, k, rows = [], 0, []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant": pending += list(m.get("tool_calls") or [])
        if m["role"] == "tool":
            k += 1; c = pending.pop(0) if pending else {"name": m.get("name"), "args": {}}
            text = str(m["text"]); o = orig.get(k, text) if text.startswith("[reuse]") else text
            rows.append((c["name"], c.get("args") or {}, o, sum(x["role"] == "assistant" for x in msgs[i + 1:])))
    denom, ctx = 0, 3144
    for m in msgs:
        if m["role"] == "assistant": denom += ctx
        ctx += len(str(m.get("text") or "")) + len(json.dumps(m.get("tool_calls") or []))
    return rows, denom

SHOW = os.environ.get("SHOW")

def unfold(mod, sent, ref_out):
    if hasattr(mod, "reconstruct"): return mod.reconstruct(sent, ref_out)
    lines, num = mod.raw_lines(ref_out); return mod.render(mod.decode(sent, lines), num)

def run(mod, rows, res, multi=False):
    cr = mod.ContentReuse(); msgs = []; cr._messages = msgs
    for name, args, o, riders in rows:
        sent = cr.process(name, args, o); msgs.append({"role": "tool", "text": sent})
        ev = cr.events[-1]; res["saved"] += (len(o) - len(sent)) * riders
        if ev["kind"] in ("exact", "diff", "contain"):
            res["n_" + ev["kind"]] += 1; res["saved_" + ev["kind"]] += (len(o) - len(sent)) * riders
            ref = cr._by_k[ev["ref"]]; res["chain"] += ref.depth > 0; res["maxdepth"] = max(res["maxdepth"], ev["depth"])
            try: ok = unfold(mod, sent, ref.output) == o
            except Exception: ok = False
            res["rt_fail"] += not ok
            miss = critical_tokens(o) - critical_tokens(sent) - critical_tokens(ref.output)
            res["crit_miss"] += bool(miss)
            if miss and ev["kind"] == "contain":   # only grep's 200-char clip can cut a token
                clip = "\n".join(new._shown(": ", new._split(l)[1]) for l in ref.output.split("\n"))
                res["crit_miss_clip"] += not (miss - critical_tokens(clip))
            if miss and SHOW: print("CRIT", ev["kind"], ev["label"], "ref", ref.label, sorted(miss)[:6])
        if multi and ev["kind"] in ("contain", "full") and ev["tool"] in new.WRAPPED and ev["kind"] != "pass":
            e = cr._by_k[ev["k"]]   # union of lines marked against any usable held ref (upper bound)
            live = {m["text"] for m in msgs[:-1]}
            held = [x for x in map(cr._by_k.get, cr._klsh.query(e.ksig)) if x.k != e.k and cr._usable(x, None, live)]
            held.sort(key=lambda x: -cr._containment(e, x))
            if held:
                folds = [new.contain(o, x.output, "h").split("\n")[1:] for x in held[:3]]
                lines = o.split("\n"); best = len(o) if ev["kind"] == "full" else len(sent)
                union = sum(min(len(f[i]) for f in folds) for i in range(len(lines))) + len(lines) + 220
                if len(o) - union >= max(200, .3 * len(o)) and union < best:
                    res["multi_extra"] += (best - union) * riders
    res["outputs"] += len(rows)

VARIANTS = [("V1_d1", 1, 0), ("V2_d3", 3, 0), ("V3_d1x", 1, 1), ("V4_d2", 2, 0)]

def main(key_mins):
    files = sorted(glob.glob(os.path.join(SUB, ".cache/trace_live/traces/*.json")))
    variants = [("old", old, None)] + [(n, new, (d, x)) for n, d, x in VARIANTS]
    agg = collections.defaultdict(collections.Counter); nt = collections.Counter()
    for f in files:
        t = json.load(open(f)); ds = tid_ds.get(t["tid"], "?"); rows, denom = calls_outputs(t)
        nt[ds] += 1; nt["ALL"] += 1
        for name, mod, k in variants:
            if k: new.MAX_DEPTH, new.EXACT_SLACK = k
            r = collections.Counter(); run(mod, rows, r)
            depth = r.pop("maxdepth", 0)
            for d in (ds, "ALL"):
                agg[(d, name)].update(r); agg[(d, name)]["denom"] += denom
                agg[(d, name)]["maxdepth"] = max(agg[(d, name)]["maxdepth"], depth)
    print("traces:", dict(nt))
    for (d, name), A in sorted(agg.items()):
        p = lambda key: 100 * A[key] / A["denom"]
        print("%-9s %-8s saving=%5.2f%%  (exact %4.2f diff %4.2f contain %4.2f)  folds exact=%d diff=%d contain=%d "
              "chain=%d | rt_fail=%d crit_miss=%d (clip-only %d) maxdepth=%d%s" % (d, name, p("saved"), p("saved_exact"), p("saved_diff"),
              p("saved_contain"), A["n_exact"], A["n_diff"], A["n_contain"], A["chain"], A["rt_fail"], A["crit_miss"], A["crit_miss_clip"],
              A["maxdepth"], ""))

main([int(a) for a in sys.argv[1:]] or [new.KEY_MIN])
