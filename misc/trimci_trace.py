"""Record TrimCI's expand -> (local trim) -> global trim iterations on a REPLAY of a production run.

No solver change: `traced()` temporarily wraps the three module-level stage functions of
`classical.trimci.graph_arrays` (expand_arrays, local_trim_arrays, global_trim_arrays) with
recorders that call the originals unchanged, so a traced solve is bit-identical to an untraced
one (tests/test_trimci_trace.py checks that). `replay_select_start` then re-runs ONE start of a
production Phase-0 select stage exactly as `select_phase0_arrays` ran it (same H, same seed
base, same stratified init, same rungs, seeds s, s+1, ...) and checks every rung's energy against
the production record (`phase0_select`), so the trace IS that production start, not a look-alike.

What is recorded, per iteration (one expand + trims):
  core_ferm, core_bos, core_coeffs : the core BEFORE expansion and its amplitudes
  pool_ferm, pool_bos              : the pool = core rows [0, N) + the scored candidates
  local_survivors                  : pool row indices kept by the local trim (absent when the
                                     driver skips it -- see below)
  kept                             : pool row indices that the global trim kept (the new core)
  new_coeffs, energy               : the new core's amplitudes and the energy of the
                                     diagonalization the global trim ran
NOTE 1 (production): with the default pool_factor=3, local_keep_ratio=4 the driver SKIPS the
local trim (each group would keep all its members), so production cycles are expand -> global
trim; `local_trim_ran` says which.
NOTE 2 (energy convention): `energy` is the ground energy of the whole set the global trim
diagonalized (core + candidates), before truncation, which is what `res.energy` and the
`phase0_select` record report. It is NOT the energy of the truncated core re-diagonalized.

Bit layout (compact modes of build_from_eft, verified against src_PI/utils/LatticeGeometry.py):
  fermion word bit m (m = 0..4*sites-1): site = m // 4, slot = m % 4 = 2*spin + isospin
      (spin 0 = up, 1 = down; isospin 0 = proton, 1 = neutron)
  boson column b (b = 0..3*sites-1): site = b // 3, pion species = b % 3 (pi_1, pi_2, pi_3),
      value = occupation number 0..N_f-1
  site index i -> coordinates (x, y, z) = (i % L, (i // L) % L, i // L**2)

    python -m misc.trimci_trace --shard data/classical/2026-09-25/bare_Asweep_nb3_293963/bare_L2d3_A4_s0.json \
        --starts 0 5 --rungs 1000 2000 --out <dir>
"""
import argparse
import contextlib
import json
import os
import time
from collections import Counter

import numpy as np

import classical.trimci.graph_arrays as ga


@contextlib.contextmanager
def traced(log=None, sink=None):
    """Within the block, every stage call of graph_arrays is recorded, one dict per iteration:
    appended to `log` (a list), and/or handed to `sink(rec)` once the iteration is complete
    (then dropped, so a long run does not hold its pools in memory). The wrapped functions
    return exactly what the originals return. `ground_state_arrays` is wrapped too, only to
    tag each record with the call's seed, n_dets and iteration number (rec["ctx"]).

    Forked workers (select_phase0_arrays with >1 worker) inherit the wrappers, so a sink that
    writes files records every start from inside its own worker; a `log` list does not (each
    child appends to its own copy), so pass a sink for parallel runs."""
    orig = (ga.expand_arrays, ga.local_trim_arrays, ga.global_trim_arrays, ga.ground_state_arrays)
    o_exp, o_loc, o_glob, o_gs = orig
    cur = {}
    ctx = {}

    def gs(H, n_elec, *a, **k):
        prev = dict(ctx)
        ctx.clear()
        ctx.update(seed=k.get("seed"), n_dets=int(k.get("n_dets", a[0] if a else 200)),
                   warm=k.get("initial_core") is not None, iter=0)
        try:
            return o_gs(H, n_elec, *a, **k)
        finally:
            ctx.clear()
            ctx.update(prev)

    def expand(H, core_ferm, core_bos, coeffs, *a, **k):
        pf, pb = o_exp(H, core_ferm, core_bos, coeffs, *a, **k)
        cur.clear()
        cur.update({"core_ferm": np.array(core_ferm), "core_bos": np.array(core_bos),
                    "core_coeffs": np.array(coeffs), "pool_ferm": np.array(pf),
                    "pool_bos": np.array(pb), "local_trim_ran": False, "ctx": dict(ctx)})
        return pf, pb

    def local(H, pool_ferm, pool_bos, num_groups, keep_per_group, rng):
        idx = o_loc(H, pool_ferm, pool_bos, num_groups, keep_per_group, rng)
        cur["local_trim_ran"] = True
        cur["local_survivors"] = np.array(idx)
        return idx

    def glob(H, ferm, bos, keep, *a, **k):
        cf, cb, co, E = o_glob(H, ferm, bos, keep, *a, **k)
        rec = dict(cur)
        # map the kept rows back to pool row indices (rows are unique within the pool)
        pool = np.hstack([rec["pool_ferm"], rec["pool_bos"].astype(np.uint64)])
        kept = np.hstack([cf, cb.astype(np.uint64)])
        dt = np.dtype((np.void, pool.dtype.itemsize * pool.shape[1]))
        pv, kv = np.ascontiguousarray(pool).view(dt).ravel(), np.ascontiguousarray(kept).view(dt).ravel()
        order = np.argsort(pv)
        rec["kept"] = order[np.searchsorted(pv[order], kv)]
        rec["survivors_in"] = int(ferm.shape[0])
        rec["new_coeffs"] = np.array(co)
        rec["energy"] = float(E)
        if "iter" in ctx:
            ctx["iter"] += 1
        if log is not None:
            log.append(rec)
        if sink is not None:
            sink(rec)
        cur.clear()
        return cf, cb, co, E

    (ga.expand_arrays, ga.local_trim_arrays, ga.global_trim_arrays,
     ga.ground_state_arrays) = expand, local, glob, gs
    try:
        yield log
    finally:
        (ga.expand_arrays, ga.local_trim_arrays, ga.global_trim_arrays,
         ga.ground_state_arrays) = orig


def _summary_row(rec, n_sites):
    new_ferm = rec["pool_ferm"][rec["kept"]]
    return {"N_core": int(rec["core_ferm"].shape[0]), "N_pool": int(rec["pool_ferm"].shape[0]),
            "N_kept": int(rec["kept"].shape[0]), "local_trim_ran": rec["local_trim_ran"],
            "energy": rec["energy"],
            "core_class_weights": class_weights(rec["core_ferm"], rec["core_coeffs"], n_sites),
            "new_class_weights": class_weights(new_ferm, rec["new_coeffs"], n_sites),
            "pool_new_nucleon_configs": int(len(set(rec["pool_ferm"][:, 0].tolist())
                                                - set(rec["core_ferm"][:, 0].tolist())))}


class DirSink:
    """Stream each iteration to `out_dir` as it completes (safe inside forked workers: each
    start writes only its own files). Select-stage rungs are labelled by the START's seed
    (the call's seed minus the rung index, as `_select_worker` seeds rung i with s + i);
    rungs past the select stage are labelled "grow". Pools are saved only for `full_rungs`.

      <label>_r<rung>_it<NN>.npz   arrays as in the module docstring
      <label>.jsonl                one summary row per iteration (class weights, energy, ...)
    """

    def __init__(self, out_dir, select_rungs, n_sites, full_rungs=()):
        self.out_dir, self.sel = out_dir, [int(r) for r in select_rungs]
        self.n_sites, self.full = int(n_sites), {int(r) for r in full_rungs}
        os.makedirs(out_dir, exist_ok=True)

    def label(self, c):
        r = c.get("n_dets")
        if r in self.sel and c.get("seed") is not None:
            return f"start{int(c['seed']) - self.sel.index(r)}", "select"
        return "grow", "grow"

    def __call__(self, rec):
        c = rec["ctx"]
        lab, phase = self.label(c)
        r, it = int(c.get("n_dets", -1)), int(c.get("iter", 0))
        arrs = {k: rec[k] for k in ("core_ferm", "core_bos", "core_coeffs", "kept", "new_coeffs")}
        if r in self.full:
            arrs.update(pool_ferm=rec["pool_ferm"], pool_bos=rec["pool_bos"])
            if rec["local_trim_ran"]:
                arrs["local_survivors"] = rec["local_survivors"]
        fn = f"{lab}_r{r}_it{it:02d}.npz"
        np.savez_compressed(os.path.join(self.out_dir, fn), **arrs)
        row = {"label": lab, "phase": phase, "rung": r, "iter": it, "call_seed": c.get("seed"),
               "file": fn, "pool_saved": r in self.full, **_summary_row(rec, self.n_sites)}
        with open(os.path.join(self.out_dir, f"{lab}.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")


# ------------------------------------------------------------------ decoding

def decode_ferm(word, n_sites):
    """[(site, spin, isospin)] occupied by one fermion bitmask."""
    return [(m // 4, (m % 4) // 2, m % 2) for m in range(4 * n_sites) if (int(word) >> m) & 1]


def site_counts(word, n_sites):
    return Counter(s for s, _, _ in decode_ferm(word, n_sites))


def partition(word, n_sites):
    return tuple(sorted(site_counts(word, n_sites).values(), reverse=True))


def pions(bos_row):
    """(n_sites, 3) pion occupations of one determinant."""
    b = np.asarray(bos_row, dtype=int)
    return b.reshape(-1, 3)


def class_weights(ferm, coeffs, n_sites):
    """Summed |c|^2 by nucleon arrangement type, normalized."""
    w = np.abs(np.asarray(coeffs)) ** 2
    out = Counter()
    for f, x in zip(ferm[:, 0] if ferm.ndim == 2 else ferm, w):
        out["+".join(map(str, partition(f, n_sites)))] += float(x)
    tot = sum(out.values()) or 1.0
    return {k: v / tot for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def arrangement_weights(ferm, coeffs, n_sites):
    """Summed |c|^2 by the exact nucleon configuration (which sites, which slots)."""
    w = np.abs(np.asarray(coeffs)) ** 2
    out = Counter()
    for f, x in zip(ferm[:, 0], w):
        out[int(f)] += float(x)
    tot = sum(out.values()) or 1.0
    return {k: v / tot for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def describe(f, b, n_sites):
    occ = decode_ferm(f, n_sites)
    nuc = " ".join(f"s{s}:{'ud'[sp]}{'pn'[iso]}" for s, sp, iso in occ)
    pi = pions(b)
    pis = " ".join(f"s{i}:{tuple(int(x) for x in row)}" for i, row in enumerate(pi) if row.any())
    return f"[{nuc}] pions {pis or 'vacuum'}"


# ------------------------------------------------------------------ replay

def build_H(shard):
    from classical.trimci import build_from_eft
    if shard.get("frame", "bare") != "bare":
        raise SystemExit("replay supports the bare frame only (no frame fit to reproduce)")
    return build_from_eft(int(shard["L"]), int(shard.get("dim", 3)), int(shard["n_b"]), transform="bare")


def replay_select_start(H, shard, k, rungs, log_by_rung):
    """Re-run start k of the shard's Phase-0 select stage over `rungs` (a prefix of the select
    rungs), exactly as `_select_worker` did, recording each rung's iterations. Returns
    [(rung, E_replay, E_production)]."""
    A = int(shard["A"])
    r0 = shard["rungs"][0]
    sel = [int(r["core"]) for r in shard["rungs"] if r.get("phase") == "0-select"]
    if list(rungs) != sel[:len(rungs)]:
        raise ValueError(f"rungs {rungs} are not a prefix of the select rungs {sel}")
    base = int(shard["phase0_seed_base"])
    n = len(r0["phase0_select"])
    starts = ga.nucleon_arrangement_starts(H, A, n, np.random.default_rng(base))
    s, prod = r0["phase0_select"][k]
    assert int(s) == base + k
    out, res = [], None
    for i, r in enumerate(rungs):
        log = []
        with traced(log):
            if i == 0:
                res = ga.ground_state_arrays(H, A, n_dets=r, seed=base + k, init_ferm=starts[k])
            else:
                res = ga.ground_state_arrays(H, A, n_dets=r, initial_core=(res.ferm_arr, res.bos_arr),
                                             seed=base + k + i)
        log_by_rung[r] = (log, res)
        out.append((r, float(res.energy), float(prod[i])))
    return starts[k], out


def save(out_dir, tag, log_by_rung, n_sites, full_rungs):
    """One npz per (rung, iteration); pools only for `full_rungs` (cores for every iteration)."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for r, (log, res) in log_by_rung.items():
        for it, rec in enumerate(log):
            arrs = {"core_ferm": rec["core_ferm"], "core_bos": rec["core_bos"],
                    "core_coeffs": rec["core_coeffs"], "kept": rec["kept"],
                    "new_coeffs": rec["new_coeffs"]}
            if r in full_rungs:
                arrs.update(pool_ferm=rec["pool_ferm"], pool_bos=rec["pool_bos"])
                if rec["local_trim_ran"]:
                    arrs["local_survivors"] = rec["local_survivors"]
            fn = f"{tag}_r{r}_it{it:02d}.npz"
            np.savez_compressed(os.path.join(out_dir, fn), **arrs)
            new_ferm = rec["pool_ferm"][rec["kept"]]
            rows.append({"rung": r, "iter": it, "file": fn, "N_core": int(rec["core_ferm"].shape[0]),
                         "N_pool": int(rec["pool_ferm"].shape[0]), "N_kept": int(rec["kept"].shape[0]),
                         "local_trim_ran": rec["local_trim_ran"], "energy": rec["energy"],
                         "pool_saved": r in full_rungs,
                         "core_class_weights": class_weights(rec["core_ferm"], rec["core_coeffs"], n_sites),
                         "new_class_weights": class_weights(new_ferm, rec["new_coeffs"], n_sites),
                         "pool_new_nucleon_configs": int(len(set(rec["pool_ferm"][:, 0].tolist())
                                                             - set(rec["core_ferm"][:, 0].tolist())))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, help="a production shard JSON with phase0_select")
    ap.add_argument("--starts", type=int, nargs="+", required=True, help="start indices k to replay")
    ap.add_argument("--rungs", type=int, nargs="+", default=[1000])
    ap.add_argument("--full-rungs", type=int, nargs="*", default=None,
                    help="rungs whose pools are saved too (default: the first rung)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    shard = json.load(open(a.shard))
    H = build_H(shard)
    n_sites = int(shard["L"]) ** 3
    full = set(a.full_rungs if a.full_rungs is not None else a.rungs[:1])
    manifest = {"source_shard": os.path.abspath(a.shard), "L": shard["L"], "A": shard["A"],
                "n_b": shard["n_b"], "frame": shard.get("frame", "bare"),
                "phase0_seed_base": shard["phase0_seed_base"], "rungs": a.rungs, "runs": []}
    for k in a.starts:
        t = time.time()
        logs = {}
        init, chk = replay_select_start(H, shard, k, a.rungs, logs)
        tag = f"start{k:02d}"
        rows = save(a.out, tag, logs, n_sites, full)
        top = logs[a.rungs[-1]][1]
        order = np.argsort(-np.abs(top.coeffs))[:5]
        manifest["runs"].append({
            "start": k, "seed": int(shard["phase0_seed_base"]) + k,
            "init_partition": "+".join(map(str, partition(init, n_sites))),
            "init_config": describe(init, np.zeros(3 * n_sites, int), n_sites),
            "check": [{"rung": r, "E_replay": e, "E_production": p, "diff": e - p} for r, e, p in chk],
            "iterations": rows,
            "final_top5": [{"weight": float(abs(top.coeffs[i]) ** 2),
                            "det": describe(top.ferm_arr[i, 0], top.bos_arr[i], n_sites)} for i in order],
            "wall_s": time.time() - t})
        worst = max(abs(e - p) for _, e, p in chk)
        print(f"start {k} ({manifest['runs'][-1]['init_partition']}): rungs {a.rungs}  "
              f"max |E_replay - E_production| = {worst:.2e} MeV  "
              f"final classes {rows[-1]['new_class_weights']}  [{time.time() - t:.0f}s]")
        with open(os.path.join(a.out, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=1)
    print(f"wrote {a.out}/manifest.json")


if __name__ == "__main__":
    main()
