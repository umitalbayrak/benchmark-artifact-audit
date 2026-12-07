"""Compare the regenerated revision results (out/) with the shipped ones (release_data/results/revision/).

    PYTHONPATH=. python tools/verify_revision.py --mode predictions|refit [--third]

Every number is compared. In `predictions` mode any difference above 1e-9 is a failure.
In `refit` mode differences are listed with their size: the large TF-IDF + LR refits are not bit-for-bit
reproducible across machines (Supplementary Table S9)."""
import argparse, json, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["predictions", "refit"], required=True); ap.add_argument("--third", action="store_true")
a = ap.parse_args()
SHIPPED = Path("release_data/results/revision")
FILES = {"rev_results.json": "out/rev_results.json", "rev_extra.json": "out/rev_extra.json", "rev_is1.json": "out/json/rev_is1.json",
         "rev_is2.json": "out/rev_is2.json", "rev_is4.json": "out/rev_is4.json"}
IGNORE = {"env", "seconds"}                       # machine description and timings
COPIED = []                                       # not recomputed in this mode
if a.mode == "predictions":
    COPIED += [("rev_is1.json", "refit_reproducibility"), ("rev_is2.json", "neutral_reference_third_corpus"),
               ("rev_is1.json", "neutral_reference_third_corpus/vitamin"), ("rev_is1.json", "neutral_reference_third_corpus/musteri")]
if not a.third:
    COPIED += [("rev_is2.json", "neutral_reference_gpu/third_corpus")]

def walk(x, y, path, out, stats):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if k in IGNORE: continue
            p = f"{path}/{k}" if path else k
            if k not in x or k not in y: out.append((p, "missing in " + ("shipped" if k not in x else "regenerated"), None)); continue
            walk(x[k], y[k], p, out, stats)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): out.append((path, f"length {len(x)} vs {len(y)}", None)); return
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f"{path}/{i}", out, stats)
    else:
        stats[0] += 1
        num = lambda z: isinstance(z, (int, float)) and not isinstance(z, bool)
        if num(x) and num(y):
            if x != x and y != y: return
            if not abs(x - y) <= 1e-9: out.append((path, f"{x} -> {y}", abs(x - y)))
        elif x != y: out.append((path, f"{x!r} -> {y!r}", None))

total = 0; report = {}
for ref, new in FILES.items():
    x = json.load(open(SHIPPED / ref)); y = json.load(open(new))
    skip = [p for f, p in COPIED if f == ref]
    diffs, stats = [], [0]; walk(x, y, "", diffs, stats)
    diffs = [d for d in diffs if not any(d[0] == s or d[0].startswith(s + "/") for s in skip)]
    total += len(diffs); report[ref] = [list(d) for d in diffs]
    mx = max((d[2] for d in diffs if d[2] is not None), default=0)
    print(f"{ref:18s} {stats[0]:6d} values compared, {len(diffs):4d} differ" + (f" (largest numeric difference {mx:.4g})" if diffs else "")
          + (f"; not recomputed in this run: {', '.join(skip)}" if skip else ""))
    for d in diffs[:15]: print("     ", d[0], ":", d[1][:120])
json.dump(report, open("out/verify_revision.json", "w"), indent=1)
if a.mode == "predictions":
    print("RESULT:", "all recomputed values identical" if not total else f"{total} differences"); sys.exit(1 if total else 0)
print(f"RESULT: {total} differing values listed in out/verify_revision.json")
