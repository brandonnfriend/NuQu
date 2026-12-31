"""How many starts are enough? Tabulate the seed-control PRIOR arm by (starts, seed block).

The classical-methods text quotes the ensemble-breadth ladder of the 2026-09-15 seed-control grid
(L=2, d=3, A=1, core 4000, PT2 off, near-vacuum init): 16 starts leave N_f=8 (n_b=3) 1.48 MeV/site
above its converged value; 64 and 256 agree to four decimals. Production uses 32 starts, which
that ladder never ran. This reads the prior-arm shards, `studyDprior_L*_r<n>[_s<seed>]_vacuuminit.json`,
and for each N_f reports every run's gap to the lowest energy any run reached there
(the converged reference; every E_var is a Ritz upper bound on the same operator).

Seed blocks: start k of a run uses seed + k, so seed 0's 16/32/64/256 are NESTED (each contains the
smaller ones). Replicates at seed 1000, 2000, ... draw disjoint blocks, so they measure how
OFTEN a given number of starts reaches the converged value, not just whether seed 0's first 32 did.

    python -m misc.seed_breadth_summary --data data/classical/<date>/seed_control_<cid> \
        data/classical/2026-09-15/seed_control_293942 [--nf 8] [--tol 0.001]
"""
import argparse
import glob
import json
import os


def load(dirs):
    """[(L, n_runs, seed, {N_f: row}, path)] for every prior-arm shard."""
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "studyDprior_*_vacuuminit.json"))):
            j = json.load(open(f))
            cfg = j.get("seed_control_cfg") or {}
            if "n_runs" not in cfg:                    # 293940's first run carries no breadth record
                continue
            out.append((int(cfg["L"]), int(cfg["n_runs"]), int(cfg.get("seed", 0)),
                        {int(r["N_f"]): r for r in j["rows"]}, f))
    return out


def table(runs, L, tol):
    """{N_f: (ref, [(n_runs, seed, E, gap_total, gap_per_site, ok)])}; duplicates (same n_runs and
    seed in two directories) are kept, so a re-run doubles as a reproducibility check."""
    sites = L ** 3
    res = {}
    nfs = sorted({nf for r in runs if r[0] == L for nf in r[3]})
    for nf in nfs:
        rows = [(nr, s, rr[nf]["E_var"]) for (LL, nr, s, rr, _) in runs if LL == L and nf in rr]
        ref = min(e for _, _, e in rows)
        res[nf] = (ref, sorted((nr, s, e, e - ref, (e - ref) / sites, (e - ref) <= tol)
                               for nr, s, e in rows))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--nf", type=int, nargs="*", default=None, help="N_f to show (default all)")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="'reached the converged value' = within this many MeV (total) of the best")
    a = ap.parse_args()
    runs = load(a.data)
    t = table(runs, a.L, a.tol)
    for nf, (ref, rows) in t.items():
        if a.nf and nf not in a.nf:
            continue
        print(f"\n=== L={a.L}  N_f={nf} (n_b={nf.bit_length() - 1})  converged reference {ref:.4f} MeV "
              f"(lowest of {len(rows)} runs)  tol {a.tol:g} MeV ===")
        print(f"{'starts':>7} {'seed':>6} {'E_var':>12} {'gap':>10} {'gap/site':>10}  reached")
        for nr, s, e, g, gps, ok in rows:
            print(f"{nr:>7} {s:>6} {e:>12.4f} {g:>10.4f} {gps:>10.4f}  {'yes' if ok else 'NO'}")
        by = {}
        for nr, _, _, _, _, ok in rows:
            by.setdefault(nr, []).append(ok)
        print("  reached by starts: " + ", ".join(f"{nr}: {sum(v)}/{len(v)}" for nr, v in sorted(by.items())))


if __name__ == "__main__":
    main()
