"""misc/trimci_trace.py: the stage recorder must not change the solve (A/B), the records must
be self-consistent, and the decoder must match the register layout in src_PI/utils/LatticeGeometry.py.

    python -m pytest -q tests/test_trimci_trace.py
"""
import numpy as np

import classical.trimci.graph_arrays as ga
from classical.trimci import build_from_eft
from misc.trimci_trace import traced, decode_ferm, partition, class_weights
from src_PI.utils.LatticeGeometry import site_to_nucleon_qubit


def _H():
    return build_from_eft(2, 1, 1, transform="bare")         # 2 sites, tiny


def _solve(H, **kw):
    return ga.ground_state_arrays(H, 2, n_dets=60, seed=7, **kw)


def test_traced_is_bit_identical_and_restores():
    H = _H()
    a = _solve(H)
    log = []
    with traced(log):
        b = _solve(H)
    assert a.energy == b.energy
    assert np.array_equal(a.ferm_arr, b.ferm_arr) and np.array_equal(a.bos_arr, b.bos_arr)
    assert np.array_equal(a.coeffs, b.coeffs)
    assert ga.expand_arrays.__name__ == "expand_arrays"        # originals restored
    assert len(log) == len(a.history) - 1                      # one record per round
    # records chain: each iteration's kept rows are the next iteration's core
    for r0, r1 in zip(log, log[1:]):
        assert np.array_equal(r0["pool_ferm"][r0["kept"]], r1["core_ferm"])
        assert np.array_equal(r0["new_coeffs"], r1["core_coeffs"])
    last = log[-1]
    assert np.array_equal(last["pool_ferm"][last["kept"]], a.ferm_arr)
    assert last["energy"] == a.energy
    # the pool starts with the core
    for r in log:
        n = r["core_ferm"].shape[0]
        assert np.array_equal(r["pool_ferm"][:n], r["core_ferm"])


def test_traced_records_local_trim_when_it_runs():
    H = _H()
    a = _solve(H, pool_factor=6)                               # 1+pf > local_keep_ratio
    log = []
    with traced(log):
        b = _solve(H, pool_factor=6)
    assert a.energy == b.energy and np.array_equal(a.ferm_arr, b.ferm_arr)
    assert any(r["local_trim_ran"] for r in log)


def test_decoder_matches_register_layout():
    H = build_from_eft(2, 3, 3, transform="bare")
    imap = H.meta["fermion_index_map"]
    for site in range(8):
        for spin in (0, 1):
            for iso in (0, 1):
                m = imap[site_to_nucleon_qubit(site, (spin, iso), 3)]
                assert decode_ferm(1 << m, 8) == [(site, spin, iso)]
    full = sum(1 << m for m in range(4))
    assert partition(full, 8) == (4,)
    f = np.array([[full], [0b10111]], dtype=np.uint64)
    w = class_weights(f, np.array([np.sqrt(0.75), np.sqrt(0.25)]), 8)
    assert abs(w["4"] - 0.75) < 1e-12 and abs(w["3+1"] - 0.25) < 1e-12


def test_dirsink_records_every_start_in_forked_select(tmp_path=None):
    """The production path: select_phase0_arrays forks workers; each must stream its own
    start through the inherited wrappers, and the result must equal the untraced one."""
    import json, os, tempfile
    from misc.trimci_trace import DirSink
    H = build_from_eft(2, 2, 1, transform="bare")              # 4 sites
    rungs = [60, 120]
    starts = ga.nucleon_arrangement_starts(H, 2, 3, np.random.default_rng(5))
    a = ga.select_phase0_arrays(H, 2, rungs, 3, seed=5, init_ferms=starts, n_workers=2)
    d = tempfile.mkdtemp()
    with traced(None, sink=DirSink(d, rungs, 4, full_rungs=[60])):
        b = ga.select_phase0_arrays(H, 2, rungs, 3, seed=5, init_ferms=starts, n_workers=2)
    assert a[1] == b[1]                                        # every start's energies
    assert np.array_equal(a[0][-1].ferm_arr, b[0][-1].ferm_arr)
    for k in range(3):
        rows = [json.loads(x) for x in open(os.path.join(d, f"start{5 + k}.jsonl"))]
        assert sorted({r["rung"] for r in rows}) == rungs
        for i, r in enumerate(rungs):                          # last iteration of each rung = record
            last = [x for x in rows if x["rung"] == r][-1]
            assert abs(last["energy"] - a[1][k][1][i]) < 1e-12
        f60 = np.load(os.path.join(d, f"start{5 + k}_r60_it00.npz"))
        f120 = np.load(os.path.join(d, f"start{5 + k}_r120_it00.npz"))
        assert "pool_ferm" in f60 and "pool_ferm" not in f120     # pools only for full_rungs


def test_trace_off_by_default():
    import contextlib, os
    from misc.run_frame_shard import _trace_context
    os.environ.pop("NUQU_TRACE", None)
    assert isinstance(_trace_context(None, None, [1000]), contextlib.nullcontext)
