"""Grow-every-start test of the start count (2026-12-30): hpc/detsvsL/submit_start_count.sh +
misc/start_count_test.py.

  * the first n starts of a 64-start shard ARE a production n-start ensemble's starts: the
    stratified fermion inits are sequential draws from one rng(seed), and start k's seed is base+k;
  * analyze(): production pick = lowest at the select rung, best = lowest at the top rung, gaps to
    the lowest over all starts, disjoint blocks, basin grouping;
  * the submit grid: 4 shards x 64 starts, select core = ladder top = 256k (a 1000*2^k rung),
    disjoint seed blocks, PT2 off, production settings otherwise.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from misc import start_count_test as sc  # noqa: E402


def test_first_n_starts_are_the_production_ensemble():
    from classical.trimci.graph_arrays import nucleon_arrangement_starts
    from classical.trimci.hamiltonian import build_from_eft
    H = build_from_eft(2, 3, 3)
    for A in (1, 3):
        full = nucleon_arrangement_starts(H, A, 64, np.random.default_rng(1000))
        for n in (16, 32):
            assert nucleon_arrangement_starts(H, A, n, np.random.default_rng(1000)) == full[:n]


def _shard(d, seed, energies, cores=(1000, 16000, 256000), L=2):
    base = 1000 * seed
    rungs = [{"core": c, "phase": "0-select", "E_var": min(e[i] for e in energies)}
             for i, c in enumerate(cores)]
    rungs[0]["phase0_select"] = [[base + k, list(e)] for k, e in enumerate(energies)]
    json.dump({"seed": seed, "L": L, "rungs": rungs},
              open(os.path.join(d, f"bare_L{L}d3_A1_s{seed}.json"), "w"))


def test_analyze():
    d = tempfile.mkdtemp()
    try:
        # 4 starts: start 1 is lowest at 16k but ends 8 MeV (1/site) above start 2 at 256k
        _shard(d, 0, [(10, 5, 1.0), (9, 3, 8.0), (11, 6, 0.0), (12, 7, 0.0)])
        _shard(d, 1, [(10, 5, 0.0), (10, 6, 0.0), (10, 7, 0.0), (10, 8, 0.0)])
        r = sc.analyze(sc.load([d]), sizes=(2, 4), select_core=16000, tol_ps=0.01)
        assert r["reference"] == 0.0 and r["select_core"] == 16000 and r["n_starts"] == 8
        b2 = r["sizes"][2]
        assert [(x["shard"], x["first"]) for x in b2] == [(0, 0), (0, 2), (1, 0), (1, 2)]
        assert b2[0]["pick_seed"] == 1 and abs(b2[0]["pick_gap_ps"] - 1.0) < 1e-12
        assert abs(b2[0]["best_gap_ps"] - 0.125) < 1e-12 and not b2[0]["best_ok"]
        assert [x["pick_ok"] for x in b2] == [False, True, True, True]
        assert b2[0]["production_like"] and not b2[1]["production_like"]
        b4 = r["sizes"][4]
        assert [x["best_ok"] for x in b4] == [True, True] and not b4[0]["pick_ok"]
        assert r["basins"] == [(0.0, 6), (0.125, 1), (1.0, 1)]
    finally:
        shutil.rmtree(d)


def _grid(mode=None):
    tmp = tempfile.mkdtemp()
    try:
        shutil.copy(os.path.join(_ROOT, "hpc", "detsvsL", "submit_start_count.sh"), tmp)
        os.makedirs(os.path.join(tmp, "bin"))
        stub = os.path.join(tmp, "bin", "condor_submit")
        open(stub, "w").write("#!/bin/sh\necho fake-submit $*\n")
        os.chmod(stub, 0o755)
        env = {k: v for k, v in os.environ.items() if k not in ("SEEDS", "P0RUNS", "MAXCORE")}
        env["PATH"] = os.path.join(tmp, "bin") + os.pathsep + env["PATH"]
        p = subprocess.run(["sh", "submit_start_count.sh"] + ([mode] if mode else []), cwd=tmp, env=env,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        tag = "startcountA8" if mode == "a8" else "startcount"
        cdir = [x for x in os.listdir(tmp) if x.startswith("campaign_") and x.endswith(tag)][0]
        keys = "CAMP FRAME NB L A SEED MAXCORE NRUNGS P0RUNS MEM CPUS MAXRUNGSEC PRIO".split()
        rows = [dict(zip(keys, ln.split())) for ln in open(os.path.join(tmp, cdir, "grid.txt"))]
        assert [r["SEED"] for r in rows] == ["0", "1", "2", "3"]
        want = ("8", "128", "172800") if mode == "a8" else ("1", "64", "86400")
        for r in rows:
            assert (r["FRAME"], r["NB"], r["L"], r["P0RUNS"]) == ("bare", "3", "2", "64")
            assert (r["A"], r["MEM"], r["MAXRUNGSEC"]) == want
            top = max(1000 * 2 ** k for k in range(int(r["NRUNGS"])) if 1000 * 2 ** k <= int(r["MAXCORE"]))
            assert top == int(r["MAXCORE"]) == 256000      # the ladder really ends at MAXCORE
        sub = open(os.path.join(tmp, cdir, "startcount.sub")).read()
        for s in ("NUQU_PHASE0_SELECT_CORE=$(MAXCORE)", "NUQU_PHASE0_SEED_STRIDE=1000",
                  "NUQU_PHASE0_INIT=stratified", "NUQU_PT2_MAX_CORE=1", "NUQU_WARM_GROW=1",
                  "NUQU_PHASE0_RUNS=$(P0RUNS)", "request_disk            = 300M"):
            assert s in sub, s
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_submit_grid():
    """Default mode is the A=1 grid that ran as 340914, unchanged."""
    _grid()


def test_submit_grid_a8():
    _grid("a8")


def test_submit_bad_mode():
    p = subprocess.run(["sh", os.path.join(_ROOT, "hpc", "detsvsL", "submit_start_count.sh"), "zz"],
                       capture_output=True, text=True, cwd=tempfile.gettempdir())
    assert p.returncode == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_start_count: PASS")
