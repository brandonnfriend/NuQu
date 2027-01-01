"""
One (frame, L, A/filling, seed) SHARD — the unified deep-run + frame-comparison worker.

Builds the bare EFT Hamiltonian, applies a FRAME (bare | gaussian squeeze | COO
fermionic orbital optimization | gaussian+COO | bogoliubov) via
frame_workflow._build_frame, then runs an independent core ladder for one seed
(n_runs=1). Writes its per-rung energies to JSON and RE-SAVES after every rung, so a
shard that OOMs or times out at a deep rung still keeps everything it finished (needed
for the 1M-state push where big-L shards won't reach the top).

Two campaigns use it:
  * deep dilute (Task 1): --frame gaussian --A 1 --max-core 1024000   (certainly converge)
  * frame x filling (Task 2): --filling 0.5 --frame {bare,gaussian,coo,gaussian+coo}
    -- how fermionic (COO) vs boson (squeeze) frames help as nucleon interaction grows.

    python -m misc.run_frame_shard --L 3 --seed 0 --frame coo --filling 1.0 --out x.json

RESUME (2026-10-08, infrastructure C1). In the warm-grow ladder every finished rung's core
is also checkpointed beside the JSON (`<stem>.core.npz`, see classical/trimci/checkpoint).
With `--resume`, a restart that finds the JSON + a checkpoint whose settings match
continues from the next rung (bit-identical to an uninterrupted run); a finished shard
exits 0 at once; a mismatched checkpoint is refused (exit 2) rather than mixed. Each rung
also records its peak RSS and the solver's pool sizes (`mem`, infrastructure C3).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src_PI.utils.manifest import build_manifest
from classical.trimci import build_from_eft, frame_workflow, frame
from classical.trimci import checkpoint as ckpt
from classical.trimci.graph_arrays import peak_rss_mb
from classical.trimci.back_evaluate import back_evaluate_frame
from classical.trimci.frame_qpe import warmstart_overlap
from classical.trimci.observables import occupation_tail, occupation_histogram
from classical.trimci.lf import compactness
from classical.trimci.run_cpp import (_adaptive_ladder_solve, _pick_solver,
                                      three_phase_growing_run, growing_ladder,
                                      default_ladder)


def phase0_seed_base(seed, stride, phase0_runs):
    """Base seed of the warm-grow Phase-0 ensemble for shard `seed`.

    The ensemble draws its `phase0_runs` inits from seeds `base, base+1, ...`. With the old
    base = seed (stride 1), shards 0/1/2 shared all but one or two of their 32 inits and
    almost always kept the SAME best one: the 293959 L=2 ladders are bit-identical across
    seeds, and so are 292477's at L=3. A stride >= phase0_runs gives every shard a
    disjoint block of inits, so the seeds are really independent searches. Shard seed 0
    has base 0 either way, so seed-0 shards are unchanged. stride=1 keeps the legacy
    (overlapping) behavior for comparison."""
    if stride != 1 and stride < phase0_runs:
        raise ValueError(f"phase0 seed stride {stride} < phase0_runs {phase0_runs}: "
                         "neighbouring shards would share inits")
    return int(seed) * int(stride)


def _trace_context(args, H, ladder_rungs):
    """NUQU_TRACE=1: a misc.trimci_trace recorder streaming every iteration of this run to
    <shard dir>/../trace/<shard stem>/ (pools saved for the rungs in NUQU_TRACE_FULL_RUNGS,
    default "1000 2000 16000"). Unset: a no-op context, so the default run is unchanged.
    A restarted job moves an earlier trace aside rather than appending to it."""
    import contextlib
    if os.environ.get("NUQU_TRACE", "0") != "1":
        return contextlib.nullcontext()
    from misc.trimci_trace import traced, DirSink
    stem = os.path.splitext(os.path.basename(args.out))[0]
    tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.out))), "trace", stem)
    if os.path.isdir(tdir) and os.listdir(tdir):
        os.rename(tdir, f"{tdir}.prev{int(time.time())}")
    # separators: space, comma or underscore (Condor's environment string cannot hold spaces)
    full = [int(x) for x in os.environ.get("NUQU_TRACE_FULL_RUNGS", "1000 2000 16000")
            .replace("_", " ").replace(",", " ").split()]
    sc = args.phase0_select_core
    rungs = sorted(int(r) for r in ladder_rungs)
    sel = [r for r in rungs if sc is not None and r <= sc] or rungs[:1]
    sites = int(H.meta.get("num_sites") or args.L ** args.dim)
    print(f"[frameshard] TRACE on -> {tdir} (select rungs {sel}, pools at {full})")
    return traced(None, sink=DirSink(tdir, sel, sites, full))


def _rungcore_dir(args, Hbare, has_gaussian):
    """NUQU_KEEP_RUNG_CORES=1: the directory <shard dir>/../rungcores/<shard stem>/ where
    on_rung keeps every rung's core (r<core>.npz), plus frame.json with the squeeze the
    frame applies (gaussian frames: the analytic per-mode (r*, phi) of frame.analytic_squeeze,
    which frame_workflow.optimize_frame applies as squeeze_terms(H, -r, phi); recomputed here
    from the same bare H, output only). Unset: None, and nothing extra is written."""
    if os.environ.get("NUQU_KEEP_RUNG_CORES", "0") != "1":
        return None
    stem = os.path.splitext(os.path.basename(args.out))[0]
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.out))), "rungcores", stem)
    os.makedirs(d, exist_ok=True)
    info = {"frame": args.frame, "L": args.L, "dim": args.dim, "n_b": args.n_b,
            "n_bos_modes": int(Hbare.n_bos_modes),
            "mode_order": "mode b = site b//3, pion species b%3"}
    if has_gaussian:
        from classical.trimci import frame as _frame
        r, phi = _frame.analytic_squeeze(Hbare)
        info.update({"squeeze": "analytic per-mode r* (applied as squeeze_terms(H, -r, phi))",
                     "r": [float(x) for x in r], "phi": [float(x) for x in phi]})
    with open(os.path.join(d, "frame.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[frameshard] KEEP_RUNG_CORES on -> {d}")
    return d


def _mean_occupation(res, n_bos):
    """Mean boson occupation per mode of the (framed) ground state -- a near-vacuum
    diagnostic. Basis-dependent: ~0 in the squeeze frame (by design), physical in the
    bare frame. Best-effort (returns None if the result lacks arrays)."""
    try:
        c2 = np.abs(np.asarray(res.coeffs, dtype=complex)) ** 2
        tot = c2.sum()
        if tot <= 0:
            return None
        nbos = np.asarray(res.bos_arr).sum(axis=1)
        return float((c2 * nbos).sum() / (tot * n_bos))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="One frame/L/seed dets-vs-L shard")
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dim", type=int, default=3)
    ap.add_argument("--n_b", type=int, default=2)
    ap.add_argument("--frame", default="gaussian",
                    help="bare | gaussian | coo | gaussian+coo | lf | gaussian+lf | "
                         "gaussian+coo+lf | bogoliubov")
    ap.add_argument("--A", type=int, default=1, help="nucleon count (dilute)")
    ap.add_argument("--filling", type=float, default=None,
                    help="if set, A = round(filling * sites) (overrides --A)")
    ap.add_argument("--ladder-mode", default="grow", choices=["grow", "independent"],
                    help="'grow' = Phase-0 heavy ensemble then warm-start growth (default); "
                         "'independent' = the old from-scratch solve per rung")
    ap.add_argument("--ladder-start", type=int, default=1000,
                    help="smallest core = the Phase-0 ensemble core (grow mode)")
    ap.add_argument("--n-rungs", type=int, default=11, help="1000 x2^10 -> 1,024,000")
    ap.add_argument("--max-core", type=int, default=1024000)
    ap.add_argument("--max-rung-seconds", type=float, default=14400.0, help="4h/rung cap")
    ap.add_argument("--phase0-runs", type=int, default=64,
                    help="Phase-0 ensemble seeds (heavy small-core search; grow mode)")
    # SEARCH LEVERS (2026-09-24), warm-grow only; all default OFF = unchanged solve.
    ap.add_argument("--phase0-select-core", type=int, default=None,
                    help="grow every Phase-0 init to this core and keep the lowest there")
    ap.add_argument("--phase0-init", choices=["random", "stratified"], default="random",
                    help="stratified = Phase-0 inits cycle through nucleon-arrangement types")
    ap.add_argument("--novel-ferm-frac", type=float, default=0.0,
                    help="reserve this fraction of N pool slots for new nucleon configs")
    ap.add_argument("--novel-keep-frac", type=float, default=0.0,
                    help="reserve this fraction of core slots for new nucleon configs")
    ap.add_argument("--phase0-workers", type=int, default=None,
                    help="fork workers for the Phase-0 select stage")
    ap.add_argument("--phase0-seed-stride", type=int, default=1000,
                    help="warm-grow Phase-0 inits are seed*stride + k: disjoint per shard "
                         "(1 = legacy overlapping blocks; see phase0_seed_base)")
    # frame-optimization (COO orbopt / LF displacement) knobs
    ap.add_argument("--phase0-core", type=int, default=2000, help="frame-opt core")
    ap.add_argument("--frame-runs", type=int, default=16, help="COO orbopt num_runs")
    ap.add_argument("--orbopt-cycles", type=int, default=10)
    # Phase-1 co-evolution (grow mode). Faithful TrimCI: SLOW γ=1.1 growth as a single
    # WARM-STARTED trajectory, frame refit each round. 'doubling-fresh' = the legacy
    # comparison arm (doubling rungs, fresh ensemble re-fit from H_bare per rung).
    ap.add_argument("--phase1-mode", default="coevolve",
                    choices=["coevolve", "doubling-fresh"],
                    help="Phase-1: 'coevolve' (γ=1.1 warm-started, default) | "
                         "'doubling-fresh' (legacy A/B arm)")
    ap.add_argument("--phase1-growth", type=float, default=1.1,
                    help="Phase-1 det-space growth per round (coevolve mode)")
    ap.add_argument("--squeeze-opt", default="analytic", choices=["analytic", "numerical"],
                    help="'analytic' closed-form r* | 'numerical' re-optimizes r by "
                         "energy each Phase-1 round (logs ΔE vs analytic — the r* study)")
    ap.add_argument("--refine-points", type=int, default=5,
                    help="local-scan points per Phase-1 frame refinement (coevolve)")
    ap.add_argument("--profile", default="hpc", choices=["hpc", "smoke"],
                    help="default ladder sizes: 'hpc' = L-scaled ceiling, 'smoke' = tiny")
    ap.add_argument("--phase1-max-dets", type=int, default=None,
                    help="override Phase-1 co-evolution endpoint (default: L-ceiling/10)")
    ap.add_argument("--phase2-max-dets", type=int, default=None,
                    help="override Phase-2 frozen-expansion ceiling (default: 2^(22-L))")
    ap.add_argument("--ladder-n-runs", type=int, default=1,
                    help="ensemble runs PER LADDER RUNG (independent mode); >1 gives robust "
                         "convergence, needed when the boson init is unbiased")
    ap.add_argument("--boson-init-mean", default=None,
                    help="boson init: a float (truncated-geometric mean ~vacuum) or 'none' "
                         "(UNIFORM over [0,N_f), no vacuum anchor = the unbiased control). "
                         "Default keeps the solver's 0.5.")
    ap.add_argument("--pt2-max-core", type=int, default=None,
                    help="skip EN-PT2 once the core exceeds this (its external space ~223x "
                         "core -> ~150GB at 1M, OOMs before the E_var solve). Deep runs set "
                         "this low (e.g. 64000) to reach 1M+ on E_var; PT2 stays on shallow.")
    ap.add_argument("--warm-grow", action="store_true",
                    help="independent mode: after fitting the frame ONCE (Phase 0), GROW "
                         "the core rung-to-rung warm-started from the previous rung (each "
                         "rung's space contains the last) instead of a fresh from-scratch "
                         "solve per rung. Monotone by construction -> a SMOOTH convergence "
                         "curve (no seed-jaggedness); the fix for the cost-extrapolation.")
    ap.add_argument("--exact-ref", action="store_true",
                    help="also compute the EXACT ground energy (Lanczos, guarded) as the "
                         "true E_inf for the Tier-1 cost-to-fixed-accuracy anchor. Only "
                         "feasible on small ED systems; records E_exact=None if the guard "
                         "refuses (sector too large).")
    ap.add_argument("--back-eval", action="store_true",
                    help="gaussian-only: back-evaluate each rung's framed |psi~> through the "
                         "squeeze map exp(G_sq) onto the ORIGINAL bare H, recording the "
                         "VARIATIONAL energy E_orig (>= E_exact) alongside the frame-internal "
                         "E_var. This makes the classical baseline a genuine upper bound. "
                         "Guarded to gaussian frames: the squeeze map-back is grow~1 tractable "
                         "at every L, whereas the LF/COO map-backs are intractable/unimplemented.")
    ap.add_argument("--back-support-cap", type=int, default=None,
                    help="tractability fallback for --back-eval: weight-truncate the input "
                         "state to the top-K dets before the map-back (dropped_weight is logged "
                         "to convergence-test the cap). None = full state (exact, heavier).")
    ap.add_argument("--exact-max-mem-gb", type=float, default=24.0,
                    help="memory ceiling for the exact-ref Lanczos (refuses cleanly above)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the checkpoint beside --out if one exists and its "
                         "settings match (warm-grow ladder); a finished shard exits 0; a "
                         "mismatch exits 2. Without it a restart overwrites --out.")
    ap.add_argument("--extend", action="store_true",
                    help="with --resume: continue a FINISHED shard to a deeper ladder (larger "
                         "--max-core / --n-rungs / --pt2-max-core) from its saved top core, "
                         "re-recording that rung under the new PT2 cap -- bit-identical to a "
                         "fresh run of the deeper ladder (checkpoint.extend_plan)")
    ap.add_argument("--checkpoint-dir", default=None,
                    help="where per-rung core checkpoints go (default: beside --out)")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="do not write per-rung core checkpoints")
    args = ap.parse_args()
    if args.phase0_select_core is not None and args.phase0_select_core <= 0:
        args.phase0_select_core = None             # 0 = lever off (table-driven submits)
    # only the warm-grow Phase-0 ensemble uses it; other paths keep seeding from args.seed
    p0_base = phase0_seed_base(args.seed, args.phase0_seed_stride, args.phase0_runs)
    if not args.warm_grow:
        p0_base = None

    sites = args.L ** args.dim
    A = max(1, round(args.filling * sites)) if args.filling is not None else args.A
    bim = 0.5   # solver default (near-vacuum truncated-geometric)
    if args.boson_init_mean is not None:
        bim = None if str(args.boson_init_mean).lower() == "none" else float(args.boson_init_mean)
    t0 = time.time()

    # bare H. The FRAME (any mix of squeeze/LF/COO) is a SINGLE optimization operation fit
    # INSIDE the 3-phase run (Phase 0 discovery + Phase 1 co-evolution); nothing is
    # pre-applied here. A run is just defined by WHICH transforms its frame contains.
    Hbare = build_from_eft(args.L, args.dim, args.n_b, transform="bare")
    solver, pt2_diag, _ = _pick_solver(arrays=True)
    fr = args.frame
    has_gaussian, has_lf, has_coo = "gaussian" in fr, "lf" in fr, "coo" in fr
    finfo = {"has_gaussian": has_gaussian, "has_lf": has_lf, "has_coo": has_coo,
             "method": "bare" if fr == "bare" else " + ".join(
                 x for x in ("squeeze" if has_gaussian else "",
                             "projector-LF" if has_lf else "", "COO" if has_coo else "") if x)}

    # VARIATIONAL back-evaluation (gaussian-only). The framed solve minimizes E over the
    # SQUEEZED H, so its E_var is the frame-internal energy -- variational only if the frame
    # is isospectral. Squeeze is near-isospectral (small finite-cutoff leak), so mapping the
    # framed |psi~> back through exp(G_sq) and scoring against the ORIGINAL bare H yields
    # E_orig >= E_exact -- a genuine variational upper bound (the honest classical-baseline
    # number). Squeeze's map-back is grow~1 (support doesn't fan out), so it stays tractable
    # at every L -- unlike LF (superlinear) or COO (unimplemented), which we therefore refuse.
    # The state is just the closed-form analytic (r, phi) -- core-independent, so computed once.
    back_state = None
    if args.back_eval:
        if not has_gaussian or has_lf or has_coo:
            print("[frameshard] --back-eval is gaussian-only (squeeze map-back); LF/COO "
                  "map-backs are intractable/unimplemented -> back-eval DISABLED here.")
        else:
            r_bk, phi_bk = frame.analytic_squeeze(Hbare)
            back_state = {"r": r_bk, "phi": phi_bk, "disp_gen": None,
                          "disp_scale": 0.0, "R": None}

    # EXACT reference (Tier-1): the true E_inf via guarded Lanczos on the bare H (the
    # spectrum is frame-invariant, so this is the target EVERY frame's E_var must reach).
    # core*(dE to E_exact) is the RIGOROUS cost-to-fixed-accuracy; E_exact=None when the
    # sector is too large for ED (the guard refuses cleanly), i.e. not a Tier-1 anchor.
    E_exact, exact_support = None, None
    if args.exact_ref:
        try:
            from classical.trimci.lanczos import lanczos_ground_state
            lz = lanczos_ground_state(Hbare, n_elec=A, return_vec=True,
                                      max_mem_gb=args.exact_max_mem_gb)
            E_exact = float(getattr(lz, "energy", lz[0]))
            vec = getattr(lz, "coeffs", lz[1] if isinstance(lz, tuple) and len(lz) > 1 else None)
            if vec is not None:
                vals = list(vec.values()) if hasattr(vec, "values") else vec
                exact_support = compactness(np.asarray(vals), fracs=(0.9, 0.99, 0.999, 0.9999))
        except MemoryError:
            E_exact = None
        except Exception:
            E_exact = None

    physical = {"L": args.L, "dim": args.dim, "n_b": args.n_b, "N_f": Hbare.N_f,
                "A": A, "filling": args.filling, "sites": sites,
                "n_terms": len(Hbare.terms), "frame": args.frame,
                "contact_convention": Hbare.meta["contact_convention"]}
    solver_cfg = {"ladder_mode": args.ladder_mode, "ladder_start": args.ladder_start,
                  "n_rungs": args.n_rungs, "max_core": args.max_core,
                  "warm_grow": bool(args.warm_grow), "seed": args.seed,
                  "phase0_runs": args.phase0_runs, "ladder_n_runs": args.ladder_n_runs,
                  "phase0_seed_stride": args.phase0_seed_stride,
                  "phase0_seed_base": p0_base,
                  "search_levers": {"phase0_select_core": args.phase0_select_core,
                                    "phase0_init": args.phase0_init,
                                    "novel_ferm_frac": args.novel_ferm_frac,
                                    "novel_keep_frac": args.novel_keep_frac,
                                    "phase0_workers": args.phase0_workers},
                  "pt2_max_core": args.pt2_max_core,
                  "max_rung_seconds": args.max_rung_seconds,
                  "boson_init_mean": ("none" if bim is None else bim),
                  "frame_runs": args.frame_runs, "phase0_core": args.phase0_core,
                  "orbopt_cycles": args.orbopt_cycles,
                  "back_eval": bool(args.back_eval),
                  "back_support_cap": args.back_support_cap}
    # the warm-grow ladder (the campaign path); computed here so a resume can check it
    ladder_rungs = None
    if args.ladder_mode == "independent" and args.warm_grow:
        ladder_rungs = [args.ladder_start * 2 ** k for k in range(args.n_rungs)
                        if args.ladder_start * 2 ** k <= args.max_core]
    cfg_key = ckpt.config_key(physical, solver_cfg)
    checkpointing = (not args.no_checkpoint) and ladder_rungs is not None

    # RESUME decision (before `out` is built, so a resumed run keeps the original record)
    resume = None
    extend = None
    if args.extend and not args.resume:
        print("[frameshard] --extend needs --resume", file=sys.stderr)
        sys.exit(2)
    if args.resume and os.path.exists(args.out):
        try:
            prior = json.load(open(args.out))
        except Exception as e:
            print(f"[frameshard] existing {args.out} unreadable ({e}) -> starting fresh")
            prior = None
        saved = ckpt.load_checkpoint(args.out, args.checkpoint_dir) if ladder_rungs else None
        action, info = ckpt.resume_plan(prior, saved, ladder_rungs or [], cfg_key)
        # EXTEND (2026-11-22): a done shard shallower than this ladder, or a checkpoint whose
        # only differences are ladder depth / PT2 cap, continues from its saved top core.
        if args.extend and ladder_rungs and prior is not None and saved is not None:
            top = max([int(r["core"]) for r in prior.get("rungs", [])] or [0])
            if (action == "done" and top < ladder_rungs[-1]) or action == "refuse":
                action, info = ckpt.extend_plan(prior, saved, ladder_rungs, cfg_key)
                if action == "extend":
                    extend = info
                    print(f"[frameshard] EXTEND {args.out}: ladder {info['old_rungs']} -> "
                          f"{ladder_rungs}; re-record rung index {info['rerecord_index']} "
                          f"(core {info['core'][0].shape[0]}) under pt2_max_core="
                          f"{args.pt2_max_core}, then grow")
        if action == "done":
            print(f"[frameshard] {args.out} is already done "
                  f"(rungs={[r['core'] for r in prior.get('rungs', [])]}) -> nothing to do")
            return
        if action == "refuse":
            print(f"[frameshard] REFUSING to resume {args.out}: {info['reason']}", file=sys.stderr)
            sys.exit(2)
        if action == "resume":
            resume = info
            print(f"[frameshard] RESUME from rung index {info['start_index'] - 1} "
                  f"(core {info['core'][0].shape[0]}, {info['path']}); "
                  f"{len(prior['rungs']) - info['n_rungs_keep']} unfinished rung(s) redone")
        elif action == "extend":
            pass                                     # handled below, after `out` is built
        elif ladder_rungs is None:
            print("[frameshard] --resume: only the warm-grow ladder checkpoints; starting fresh")
        else:
            print(f"[frameshard] --resume: {info.get('reason', 'no prior run')} -> starting fresh")

    out = {
        "E_exact": E_exact, "exact_support": exact_support,
        "kind": "frame_shard", "L": args.L, "dim": args.dim, "A": A,
        "filling": args.filling, "frame": args.frame, "seed": args.seed,
        "n_b": args.n_b, "N_f": Hbare.N_f, "sites": sites,
        # the contact ordering the H was actually built with. Loaders read it
        # (apply_wick_correction.shard_convention) so a Wick-built shard is not shifted
        # by +23.3725*A a second time; untagged (older) shards are legacy.
        "contact_convention": Hbare.meta["contact_convention"],
        "n_terms": len(Hbare.terms), "ladder_mode": args.ladder_mode,
        "phase0_runs": args.phase0_runs, "ladder_n_runs": args.ladder_n_runs,
        "phase0_seed_stride": args.phase0_seed_stride,
        "phase0_seed_base": p0_base,
        "search_levers": {"phase0_select_core": args.phase0_select_core,
                          "phase0_init": args.phase0_init,
                          "novel_ferm_frac": args.novel_ferm_frac,
                          "novel_keep_frac": args.novel_keep_frac,
                          "phase0_workers": args.phase0_workers},
        "boson_init_mean": ("none" if bim is None else bim),
        "frame_info": {k: v for k, v in finfo.items()
                       if isinstance(v, (str, int, float, bool))},
        "back_eval": ({"enabled": True, "frame": "gaussian(squeeze)",
                       "support_cap": args.back_support_cap,
                       "r_norm": float(np.linalg.norm(np.asarray(back_state["r"], dtype=float)))}
                      if back_state is not None else {"enabled": False}),
        "rungs": [], "done": False,
        # PROVENANCE (audit 2026-09-05, P0-5). Classical shards used to carry no commit,
        # host or timestamp -- unlike the quantum ones -- so an accepted classical result
        # could not be traced to the code that produced it. Every knob that changes the
        # physics or the solve is recorded here alongside the git state, so a shard is
        # self-describing even after it is copied out of its campaign directory.
        "manifest": build_manifest(extra={
            "run": "misc.run_frame_shard",
            "argv": sys.argv[1:],
            "physical": physical,
            "solver": solver_cfg,
            "condor": {k: os.environ.get(k) for k in
                       ("_CONDOR_SLOT", "_CONDOR_REQUEST_CPUS", "_CONDOR_REQUEST_MEMORY",
                        "OMP_THREAD_LIMIT", "PYTHON_CPU_COUNT")},
            # what the job actually ran with (run_frame_shard.sh detect_cpus, 2026-09-24):
            "threads": {k: os.environ.get(k) for k in
                        ("NUQU_CPUS_RESOLVED", "OMP_NUM_THREADS", "NUQU_NUM_WORKERS",
                         "NUQU_DEEP_SOLVE")},
        }),
    }
    wall_before = 0.0
    if extend is not None:
        # keep the ORIGINAL record (header, manifest, rungs below the saved one); the saved
        # rung is re-recorded by growing_ladder under the new PT2 cap
        out = prior
        out["rungs"] = out["rungs"][:extend["n_rungs_keep"]]
        out["done"] = False
        wall_before = float(out.get("wall_s") or 0.0)
        out.setdefault("extended", []).append({
            "from_ladder": extend["old_rungs"], "to_ladder": ladder_rungs,
            "rerecord_index": extend["rerecord_index"], "checkpoint": extend["path"],
            "max_core": args.max_core, "n_rungs": args.n_rungs,
            "pt2_max_core": args.pt2_max_core, "wall_s_before": wall_before,
            "solver": solver_cfg,
            "restart_manifest": build_manifest(extra={"argv": sys.argv[1:]}),
        })
        resume = {"core": extend["core"], "start_index": extend["start_index"],
                  "rerecord": {"coeffs": extend["coeffs"], "energy": extend["energy"]}}
    elif resume is not None:
        # keep the ORIGINAL record (header, manifest, finished rungs); only note the restart
        out = prior
        out["rungs"] = out["rungs"][:resume["n_rungs_keep"]]
        out["done"] = False
        wall_before = float(out.get("wall_s") or 0.0)
        out.setdefault("resumed", []).append({
            "from_rung_index": resume["start_index"] - 1,
            "from_core": int(resume["core"][0].shape[0]),
            "checkpoint": resume["path"],
            "wall_s_before": wall_before,
            "restart_manifest": build_manifest(extra={"argv": sys.argv[1:]}),
        })
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rungcore_dir = _rungcore_dir(args, Hbare, has_gaussian)

    def save():
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, args.out)   # atomic — a reader never sees a half-written file

    save()  # header immediately: even a shard that dies in Phase-0 leaves a record

    def on_rung(rung, res):
        r = {k: rung[k] for k in ("core", "E_var", "dE_pt2", "E_pt2", "n_ext", "wall_s", "phase",
                                  "phase0_select", "phase0_select_starts",
                                  "rung_index", "resumable", "rerecorded_from_checkpoint")
             if k in rung}
        r["mean_occ"] = _mean_occupation(res, Hbare.n_bos_modes)
        # QPE warm-start overlap p0 = |c_dominant|^2 of this (framed) core — the
        # quantity the frame->QPE bridge (task 34, I1) needs to fold ~1/p0 QPE
        # repetitions into the cost. Emitting it per-rung means future cluster
        # frame runs carry the warm-start data natively (the core itself is
        # discarded once the shard finishes). Best-effort.
        try:
            r["p0"] = warmstart_overlap(res.coeffs)
        except Exception:
            r["p0"] = None
        # Boson-cutoff TAIL: leaked GS weight a per-mode Fock cutoff N_f would DROP
        # (n_b=1 -> N_f=2 cut, n_b=2 -> N_f=4 cut), plus the per-mode occupation
        # histogram p(n). Quantifies how much probability our small n_b truncates --
        # the n_b=2-vs-1 justification. NOTE: only resolves the tail beyond level
        # (N_f-1) when the run itself uses a LARGER cutoff, so drive with --n_b>=3.
        try:
            r["occ_tail"] = occupation_tail(res, [2, 3, 4, 5, 6, 8])
            r["occ_hist"] = occupation_histogram(res).tolist()
        except Exception:
            r["occ_tail"] = None
            r["occ_hist"] = None
        # SUPPORT metrics (Tier-2 classical-cost measure): the effective # of
        # determinants the ground state lives on. participation_ratio = 1/Sum|c|^4,
        # and n{90,99,99.9,99.99} = # dets holding that cumulative weight. Tracked vs
        # core, these say whether the support has CONVERGED (plateaued -> that's the
        # classical cost) or is still growing (state not captured); their growth rate +
        # the sorted-coeff decay extrapolate the core needed at a given weight cutoff --
        # the cost claim that does NOT need the (unreachable) energy E_inf. A more
        # compact frame shrinks these (Goal 1 -> Goal 3).
        try:
            c = compactness(res.coeffs, fracs=(0.9, 0.99, 0.999, 0.9999))
            r["support"] = {k: c[k] for k in c}
        except Exception:
            r["support"] = None
        # VARIATIONAL energy E_orig via the squeeze map-back (gaussian-only, see back_state).
        # E_orig >= E_exact is the honest classical-baseline upper bound; E_var is the (only
        # near-variational) frame-internal number. gap_orig = E_orig - E_exact is the residual
        # variational penalty; back_dropped_weight (if a support_cap is set) convergence-tests
        # the fallback. Best-effort: a map-back failure never kills the rung's solve data.
        if back_state is not None:
            try:
                tb = time.time()
                be = back_evaluate_frame(Hbare, back_state, res,
                                         support_cap=args.back_support_cap)
                r["E_orig"] = be["E_orig"]
                r["back_resid"] = be["residual"]
                r["back_dropped_weight"] = be["dropped_weight"]
                r["back_converged"] = be["converged"]
                r["back_support_out"] = be["support_out"]
                r["back_wall_s"] = time.time() - tb
                if E_exact is not None:
                    r["gap_orig"] = be["E_orig"] - E_exact
            except Exception as e:
                r["E_orig"] = None
                r["back_error"] = str(e)[:200]
        # MEMORY (infrastructure C3): peak RSS of this process and of its reaped fork
        # workers (the select stage), plus the solver's own pool-size / RSS trace, so the
        # top-rung spike that Condor's 5-minute samples miss is recorded per rung.
        st = getattr(res, "stats", None) or {}
        r["mem"] = {"peak_rss_mb": round(peak_rss_mb(), 1),
                    "children_peak_rss_mb": round(peak_rss_mb(children=True), 1),
                    "solver_peak_rss_mb": st.get("peak_rss_mb"),
                    "max_pool": st.get("max_pool"), "max_surv": st.get("max_surv"),
                    "rounds": st.get("rounds"), "trace": st.get("trace")}
        out["rungs"].append(r)
        out["wall_s"] = wall_before + (time.time() - t0)
        save()   # INCREMENTAL: survive an OOM/timeout on the next (deeper) rung
        # CHECKPOINT the finished core (after the JSON, so a torn restart redoes a rung
        # rather than losing one -- see checkpoint.resume_plan)
        if checkpointing and r.get("resumable") and "rung_index" in r:
            try:
                tc = time.time()
                path = ckpt.save_checkpoint(args.out, res, r["rung_index"], ladder_rungs,
                                            cfg_key, ckpt_dir=args.checkpoint_dir)
                out["checkpoint"] = {"path": path, "rung_index": r["rung_index"],
                                     "core": r["core"],
                                     "bytes": os.path.getsize(path),
                                     "wall_s": round(time.time() - tc, 1)}
                save()
            except Exception as e:                   # never let a checkpoint kill the ladder
                print(f"[frameshard] checkpoint failed at rung {r['core']}: {e}")
        # NUQU_KEEP_RUNG_CORES=1 (output only, default off): keep EVERY rung's core, not
        # just the last checkpoint, at <campaign>/rungcores/<shard>/r<core>.npz.
        if rungcore_dir is not None:
            try:
                np.savez_compressed(os.path.join(rungcore_dir, f"r{int(r['core'])}.npz"),
                                    ferm_arr=np.asarray(res.ferm_arr), bos_arr=np.asarray(res.bos_arr),
                                    coeffs=np.asarray(res.coeffs), energy=float(res.energy),
                                    E_var=float(r["E_var"]), core=int(r["core"]),
                                    phase=str(r.get("phase", "")))
            except Exception as e:                   # never let an output hook kill the ladder
                print(f"[frameshard] rung-core save failed at rung {r['core']}: {e}")
        # TEST HOOK (tests/test_resume_ladder.py): die hard right after this rung was saved,
        # the way an OOM kill would, so the resume path is exercised deterministically.
        die = os.environ.get("NUQU_TEST_DIE_AFTER_RUNG_INDEX")
        if die not in (None, "") and r.get("rung_index") == int(die):
            print(f"[frameshard] TEST HOOK: exiting after rung index {die}", flush=True)
            os._exit(137)

    if args.ladder_mode == "grow":
        # Project-scaled ladder (our ~1M-det wall at L=2, 512k at L=3, then decreasing).
        lad = default_ladder(args.L, args.profile, phase0_core=args.phase0_core)
        phase1_max = args.phase1_max_dets or lad["phase1_max_dets"]
        phase2_max = args.phase2_max_dets or lad["phase2_max_dets"]
        # Phase-2 = γ=2.0 doubling ladder up to the ceiling; three_phase skips rungs
        # already covered by the Phase-0/Phase-1 core (so this same list works whether
        # or not the frame co-evolves — for co-evolving frames the low rungs below the
        # Phase-1 endpoint are simply skipped).
        p2, r = [], max(2 * lad["phase0_core"], 2)
        while r <= phase2_max:
            p2.append(r)
            r *= 2
        out["ladder"] = {"phase0_core": lad["phase0_core"], "phase1_max_dets": phase1_max,
                         "phase2_max_dets": phase2_max, "phase1_mode": args.phase1_mode,
                         "phase1_growth": args.phase1_growth, "squeeze_opt": args.squeeze_opt}
        save()
        three_phase_growing_run(
            Hbare, A, has_gaussian, has_lf, has_coo, phase0_core=lad["phase0_core"],
            phase0_runs=args.phase0_runs, phase0_cycles=args.orbopt_cycles,
            phase1_mode=args.phase1_mode, phase1_growth=args.phase1_growth,
            phase1_max_dets=phase1_max, squeeze_opt=args.squeeze_opt,
            refine_points=args.refine_points,
            phase1_cores=(2000, 4000, 8000), phase1_runs=args.frame_runs, phase1_cycles=3,
            phase2_rungs=p2, pt2_diag=pt2_diag, seed=args.seed, verbose=True, on_rung=on_rung,
            max_rung_seconds=args.max_rung_seconds)
    else:
        # comparison switch: fit the frame ONCE (Phase-0 only) then independent solves
        Hind, _ = frame_workflow.optimize_frame(
            Hbare, A, args.phase0_core, has_gaussian=has_gaussian, has_lf=has_lf,
            has_coo=has_coo, num_runs=args.frame_runs, cycles=args.orbopt_cycles, seed=args.seed)
        if args.warm_grow:
            # GROW within the frozen frame: Phase-0 ensemble at the smallest rung, then
            # warm-start each rung from the previous core (no from-scratch redo). Monotone
            # -> smooth convergence curve for the cost extrapolation.
            # NUQU_TRACE=1 (output only, default off): record every expand/trim iteration of
            # this run to <campaign>/trace/<shard>/ via misc/trimci_trace.py. The stage
            # functions are wrapped, not changed, so the solve is bit-identical either way.
            trace_cm = _trace_context(args, Hind, ladder_rungs)
            with trace_cm:
                growing_ladder(
                    Hind, A, ladder_rungs, phase0_runs=args.phase0_runs, seed=p0_base,
                    pt2_diag=pt2_diag, verbose=True, on_rung=on_rung,
                    max_rung_seconds=args.max_rung_seconds, pt2_max_core=args.pt2_max_core,
                    select_core=args.phase0_select_core, init_strategy=args.phase0_init,
                    novel_ferm_frac=args.novel_ferm_frac, novel_keep_frac=args.novel_keep_frac,
                    phase0_workers=args.phase0_workers,
                    resume=(None if resume is None else
                            {"core": resume["core"], "start_index": resume["start_index"],
                             **({"rerecord": resume["rerecord"]} if "rerecord" in resume else {})}))
        else:
            _adaptive_ladder_solve(
                Hind, A, args.ladder_start, args.n_rungs, solver, pt2_diag,
                max_core=args.max_core, max_rung_seconds=args.max_rung_seconds,
                n_runs=args.ladder_n_runs, seed=args.seed, verbose=True, on_rung=on_rung,
                boson_init_mean=bim, pt2_max_core=args.pt2_max_core)

    out["done"] = True
    out["wall_s"] = wall_before + (time.time() - t0)
    save()
    if checkpointing:
        ckpt.drop_previous(args.out, args.checkpoint_dir)   # a done shard keeps its final core only
    print(f"[frameshard] L={args.L} A={A} frame={args.frame} seed={args.seed} "
          f"rungs={[r['core'] for r in out['rungs']]} wall={out['wall_s']:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
