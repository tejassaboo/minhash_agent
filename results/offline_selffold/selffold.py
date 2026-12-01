"""Offline experiment (not shipped): within-output near-duplicate folding ("self-fold").

The first read of a dataset's history file is the largest single cost and no earlier output
exists to fold it against. Self-fold looks inside the one output: a JSON-object line whose
nearest earlier line (MinHash/LSH over its 3-word shingles, same key order) shares fields is
sent as  `~j {only the fields that differ}`  meaning "line j with these fields replaced".
Exact round trip is required per output or the output is sent unchanged.

Usage: python3 -B results/offline_selffold/selffold.py   (needs the private local traces)
"""
import collections, glob, json, os, re, sys
SUB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path[:0] = [SUB]
from minhash import LSHIndex, MinHasher, estimate, shingles
from experiments.replay import critical_tokens

PFX = re.compile(r"^(\s*\d+\t)?(.*)$", re.S)
REF = re.compile(r"^~(\d+) (\{.*\})$", re.S)
MIN_LINE, MIN_GAIN, MIN_J = 80, 40, 0.3
HEADER = "[reuse] lines marked ~j are line j of this output with only the listed fields changed:"


def _obj(s):
    try:
        o = json.loads(s)
    except Exception:
        return None
    return o if isinstance(o, dict) and json.dumps(o, ensure_ascii=False) == s else None


def selffold(text, bands=32, rows=4):
    """(sent, n_folded). Lines keep their numbering prefix; body becomes ~j {diff}."""
    lines = text.split("\n")
    if len(lines) < 3:
        return text, 0
    hasher, lsh = MinHasher(), LSHIndex(bands, rows)
    objs, sigs, out, n = {}, {}, [], 0
    for idx, line in enumerate(lines, 1):
        pre, body = PFX.match(line).groups()
        i = int(pre) if pre else idx   # reference by the line number the model sees
        pre, o = pre or "", _obj(body) if len(body) >= MIN_LINE else None
        best = None
        if o is not None:
            sig = hasher.signature(shingles(body))
            for j in lsh.query(sig):
                p = objs[j]
                if list(p) != list(o) or estimate(sigs[j], sig) < MIN_J:
                    continue
                diff = json.dumps({k: v for k, v in o.items() if p[k] != v}, ensure_ascii=False)
                enc = "~%d %s" % (j, diff)
                if len(body) - len(enc) >= MIN_GAIN and (best is None or len(enc) < len(best)):
                    best = enc
            objs[i], sigs[i] = o, sig
            lsh.add(i, sig)
        out.append(pre + (best or body))
        n += best is not None
    sent = HEADER + "\n" + "\n".join(out)
    if n == 0 or unfold(sent) != text or len(sent) >= len(text):
        return text, 0
    return sent, n


def unfold(sent):
    lines, bodies = sent.split("\n")[1:], {}
    out = []
    for idx, line in enumerate(lines, 1):
        pre, body = PFX.match(line).groups()
        i = int(pre) if pre else idx
        m = REF.match(body)
        if m:
            base = dict(json.loads(bodies[int(m.group(1))]))
            base.update(json.loads(m.group(2)))
            body = json.dumps(base, ensure_ascii=False)
        bodies[i] = body
        out.append((pre or "") + body)
    return "\n".join(out)


def calls_outputs(t):
    """(name, args, original output, later requests) per tool call, and the context denominator;
    the same reader as results/live_content_v2/replay_traces.py."""
    msgs, orig = t["messages"], {o["k"]: o["output"] for o in t["originals"]}
    pending, k, rows = [], 0, []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            pending += list(m.get("tool_calls") or [])
        if m["role"] == "tool":
            k += 1
            c = pending.pop(0) if pending else {"name": m.get("name"), "args": {}}
            text = str(m["text"])
            o = orig.get(k, text) if text.startswith("[reuse]") else text
            rows.append((c["name"], c.get("args") or {}, o,
                         sum(x["role"] == "assistant" for x in msgs[i + 1:])))
    denom, ctx = 0, 3144
    for m in msgs:
        if m["role"] == "assistant":
            denom += ctx
        ctx += len(str(m.get("text") or "")) + len(json.dumps(m.get("tool_calls") or []))
    return rows, denom


def main():
    """Replay each trace through shipped content.ContentReuse; self-fold outputs it sent in full."""
    ds_dir = os.path.join(os.path.dirname(SUB), "Assignment2_COMP_580/assignment2/datasets")
    tid_ds = {f[:-5]: d for d in os.listdir(ds_dir)
              if os.path.isdir(os.path.join(ds_dir, d, "env/incoming"))
              for f in os.listdir(os.path.join(ds_dir, d, "env/incoming"))}
    agg = collections.defaultdict(collections.Counter)
    for f in sorted(glob.glob(os.path.join(SUB, ".cache/trace_live/traces/*.json"))):
        t = json.load(open(f))
        ds = tid_ds.get(t["tid"], "?")
        rows, denom = calls_outputs(t)
        c = agg[ds]
        c["denom"] += denom
        cr, msgs = content.ContentReuse(), []
        cr._messages = msgs
        for name, args, o, riders in rows:
            sent = cr.process(name, args, o)
            c["v2"] += (len(o) - len(sent)) * riders
            if cr.events[-1]["kind"] == "full" or sent == o:
                folded, n = selffold(sent)
                if n:
                    c["outputs"] += 1
                    c["lines"] += n
                    c["self"] += (len(sent) - len(folded)) * riders
                    c["rt_fail"] += unfold(folded) != sent
                    c["crit_miss"] += bool(critical_tokens(sent) - critical_tokens(folded))
                    # the model would receive `folded`; keep the index on the original (as shipped)
            msgs.append({"role": "tool", "text": sent})
    tot = collections.Counter()
    print("%-10s %6s %7s %8s %9s %7s %5s" % ("dataset", "v2", "self", "v2+self", "outputs", "lines",
                                             "rtf"))
    for ds, c in sorted(agg.items()):
        tot.update(c)
        d = c["denom"] or 1
        print("%-10s %6.1f%% %6.1f%% %7.1f%% %9d %7d %5d" % (
            ds, 100 * c["v2"] / d, 100 * c["self"] / d, 100 * (c["v2"] + c["self"]) / d,
            c["outputs"], c["lines"], c["rt_fail"]))
    d = tot["denom"]
    print("%-10s %6.1f%% %6.1f%% %7.1f%% %9d %7d %5d   (lines-with-crit-token-moved outputs: %d)" % (
        "all", 100 * tot["v2"] / d, 100 * tot["self"] / d, 100 * (tot["v2"] + tot["self"]) / d,
        tot["outputs"], tot["lines"], tot["rt_fail"], tot["crit_miss"]))


if __name__ == "__main__":
    import content  # noqa: E402  (shipped settings: MAX_DEPTH=1, EXACT_SLACK=1)
    main()
