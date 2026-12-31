"""How many starts are enough? Read the grow-every-start shards (hpc/detsvsL/submit_start_count.sh).

Each shard's rung 0 carries `phase0_select` = [(seed, [E at each rung]), ...] for EVERY start, all
grown 1k -> top rung (256k). Starts are taken in run order (seed = base + k), so the first n of a
shard are exactly the starts a production n-start ensemble at that seed draws; later disjoint
blocks of n are statistically the same draw.

For each block size n and each disjoint block:
  * production pick: the start lowest at the SELECT rung (16k, what production keeps), and the
    gap of its top-rung energy to the reference;
  * best grown: the lowest top-rung energy in the block (what growing everything gives).
Reference = the lowest top-rung energy over ALL starts (every E_var bounds the same operator).
One difference from a production run: past 16k production grows the winner in the parent with
seeds base + i, while here every start grows in its worker with seeds start_seed + i. The
procedure is the same, the random draws past 16k are not, so the pick's 256k energy is a re-grow
of the production start, not a bit-identical production record.
A block "reaches" the reference when its gap is <= --tol MeV per site.

    python -m misc.start_count_test --data <dir> [<dir> ...] [--select-core 16000] [--tol 0.01]
"""
import argparse
import glob
import json
import os


def load(dirs):
    """[{"path", "seed", "L", "cores", "starts": [(start_seed, [E per rung])]}] per shard."""
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*_L*d*_A*_s*.json"))):
            j = json.load(open(f))
            rungs = j.get("rungs") or []
            if not rungs or "phase0_select" not in rungs[0]:
                continue
            sel = [r for r in rungs if r.get("phase") == "0-select"]
            out.append({"path": f, "seed": int(j["seed"]), "L": int(j["L"]),
                        "cores": [int(r["core"]) for r in sel],
                        "starts": [(int(s), [float(e) for e in es])
                                   for s, es in rungs[0]["phase0_select"]]})
    return out


def blocks(shards, n):
    """Disjoint blocks of n consecutive starts within each shard: [(shard_seed, k0, starts)]."""
    out = []
    for sh in shards:
        st = sh["starts"]
        for k0 in range(0, len(st) - n + 1, n):
            out.append((sh["seed"], k0, st[k0:k0 + n]))
    return out


def analyze(shards, sizes=(16, 32, 64), select_core=16000, tol_ps=0.01):
    cores = shards[0]["cores"]
    if any(sh["cores"] != cores for sh in shards):
        raise ValueError("shards were grown on different ladders")
    sites = shards[0]["L"] ** 3
    i_sel = max(i for i, c in enumerate(cores) if c <= select_core)
    top = [e[-1] for sh in shards for _, e in sh["starts"]]
    ref = min(top)
    res = {"cores": cores, "select_core": cores[i_sel], "top_core": cores[-1], "sites": sites,
           "reference": ref, "n_starts": len(top), "tol_ps": tol_ps, "sizes": {}}
    for n in sizes:
        rows = []
        for sseed, k0, st in blocks(shards, n):
            pick = min(st, key=lambda x: x[1][i_sel])
            best = min(st, key=lambda x: x[1][-1])
            gp, gb = (pick[1][-1] - ref) / sites, (best[1][-1] - ref) / sites
            rows.append({"shard": sseed, "first": k0, "production_like": k0 == 0,
                         "pick_seed": pick[0], "pick_gap_ps": gp, "best_gap_ps": gb,
                         "pick_ok": gp <= tol_ps, "best_ok": gb <= tol_ps})
        res["sizes"][n] = rows
    # basins: top-rung energies grouped within tol per site
    srt = sorted(top)
    groups = []
    for e in srt:
        if groups and (e - groups[-1][0]) / sites <= tol_ps:
            groups[-1][1] += 1
        else:
            groups.append([e, 1])
    res["basins"] = [((e - ref) / sites, c) for e, c in groups]
    # does the select-rung ranking predict the top-rung one? (Spearman, no scipy needed)
    xs = [e[i_sel] for sh in shards for _, e in sh["starts"]]
    res["spearman_select_vs_top"] = _spearman(xs, top)
    return res


def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0
        i = j + 1
    return r


def _spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--select-core", type=int, default=16000)
    ap.add_argument("--tol", type=float, default=0.01, help="MeV per site")
    a = ap.parse_args()
    shards = load(a.data)
    if not shards:
        raise SystemExit("no grow-every-start shards found")
    r = analyze(shards, a.sizes, a.select_core, a.tol)
    print(f"{len(shards)} shards, {r['n_starts']} starts grown {r['cores'][0]} -> {r['top_core']}; "
          f"reference (lowest at {r['top_core']}) {r['reference']:.4f} MeV = "
          f"{r['reference'] / r['sites']:.4f}/site; production picks at {r['select_core']}; "
          f"tol {a.tol:g} MeV/site")
    for n, rows in r["sizes"].items():
        pg = [x["pick_gap_ps"] for x in rows]
        bg = [x["best_gap_ps"] for x in rows]
        print(f"\n  {n:>3} starts, {len(rows)} disjoint blocks: production pick reaches the reference "
              f"{sum(x['pick_ok'] for x in rows)}/{len(rows)} (gap/site mean {sum(pg) / len(pg):.4f}, "
              f"max {max(pg):.4f}); best grown {sum(x['best_ok'] for x in rows)}/{len(rows)} "
              f"(max {max(bg):.4f})")
        for x in rows:
            print(f"      shard {x['shard']} starts {x['first']:>2}-{x['first'] + n - 1:<2}"
                  f"{' (= a production ensemble)' if x['production_like'] else '                         '}"
                  f"  pick gap {x['pick_gap_ps']:.4f}  best gap {x['best_gap_ps']:.4f}")
    print(f"\n  top-rung energies group into {len(r['basins'])} level(s) within tol: "
          + ", ".join(f"+{g:.3f}/site x{c}" for g, c in r["basins"][:8])
          + (" ..." if len(r["basins"]) > 8 else ""))
    sp = r["spearman_select_vs_top"]
    print(f"  Spearman(E at {r['select_core']}, E at {r['top_core']}) over all starts: "
          f"{'n/a' if sp is None else f'{sp:.3f}'}")


if __name__ == "__main__":
    main()
