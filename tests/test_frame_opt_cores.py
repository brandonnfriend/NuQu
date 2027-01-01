"""Per-rung core saving (NUQU_KEEP_RUNG_CORES, misc/run_frame_shard.py) and the frame-opt submit grid
(hpc/detsvsL/submit_frame_opt_cores.sh).

    python -m pytest -q tests/test_frame_opt_cores.py
"""
import json
import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from classical.trimci import build_from_eft, frame
from misc.run_frame_shard import _rungcore_dir

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _args(tmp, fr):
    return SimpleNamespace(out=os.path.join(tmp, "shards", f"{fr}_L2d1_A0_s0.json"),
                           frame=fr, L=2, dim=1, n_b=1)


def test_off_by_default():
    os.environ.pop("NUQU_KEEP_RUNG_CORES", None)
    tmp = tempfile.mkdtemp()
    try:
        assert _rungcore_dir(_args(tmp, "bare"), None, False) is None
        assert not os.path.exists(os.path.join(tmp, "rungcores"))
    finally:
        shutil.rmtree(tmp)


def test_on_writes_frame_json_with_the_applied_squeeze():
    H = build_from_eft(2, 1, 1, transform="bare")
    tmp = tempfile.mkdtemp()
    os.environ["NUQU_KEEP_RUNG_CORES"] = "1"
    try:
        d = _rungcore_dir(_args(tmp, "gaussian"), H, True)
        assert d == os.path.join(tmp, "rungcores", "gaussian_L2d1_A0_s0") and os.path.isdir(d)
        info = json.load(open(os.path.join(d, "frame.json")))
        r, phi = frame.analytic_squeeze(H)
        assert np.allclose(info["r"], r) and np.allclose(info["phi"], phi)
        assert info["n_bos_modes"] == H.n_bos_modes
        db = _rungcore_dir(_args(tmp, "bare"), H, False)
        assert "r" not in json.load(open(os.path.join(db, "frame.json")))
    finally:
        os.environ.pop("NUQU_KEEP_RUNG_CORES", None)
        shutil.rmtree(tmp)


def test_submit_grid_matches_production():
    tmp = tempfile.mkdtemp()
    try:
        shutil.copy(os.path.join(_ROOT, "hpc", "detsvsL", "submit_frame_opt_cores.sh"), tmp)
        os.makedirs(os.path.join(tmp, "bin"))
        stub = os.path.join(tmp, "bin", "condor_submit")
        open(stub, "w").write("#!/bin/sh\necho fake-submit $*\n")
        os.chmod(stub, 0o755)
        env = {k: v for k, v in os.environ.items() if k not in ("SEEDS", "MEMCAP_GB", "MAXHOLDS")}
        env["PATH"] = os.path.join(tmp, "bin") + os.pathsep + env["PATH"]
        p = subprocess.run(["sh", "submit_frame_opt_cores.sh"], cwd=tmp, env=env,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        cdir = [x for x in os.listdir(tmp) if x.startswith("campaign_")][0]
        keys = "CAMP FRAME NB L A SEED MAXCORE PT2CAP MEM CPUS MAXRUNGSEC PRIO P0W P0RUNS".split()
        rows = [dict(zip(keys, ln.split())) for ln in open(os.path.join(tmp, cdir, "grid.txt"))]
        assert len(rows) == 16
        cells = {(r["FRAME"], r["L"], r["A"], r["SEED"]) for r in rows}
        assert cells == {(f, L, A, s) for f in ("bare", "gaussian") for L in ("2", "3")
                         for A in ("0", "4") for s in ("0", "1")}
        for r in rows:
            want = {"2": ("1024000", "1024000", "32", "4", "4"),
                    "3": ("1024000", "512000", "128", "8", "8")}[r["L"]]
            assert (r["MAXCORE"], r["PT2CAP"], r["MEM"], r["CPUS"], r["P0W"]) == want
            assert r["P0RUNS"] == ("32" if r["FRAME"] == "bare" else str(16 * int(r["L"])))
        sub = open(os.path.join(tmp, cdir, "cores.sub")).read()
        for s in ("NUQU_KEEP_RUNG_CORES=1", "NUQU_PHASE0_SELECT_CORE=16000", "NUQU_PHASE0_INIT=stratified",
                  "NUQU_N_RUNGS=11", "NUQU_PHASE0_SEED_STRIDE=1000", "independent 4 3 1000"):
            assert s in sub, s
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
