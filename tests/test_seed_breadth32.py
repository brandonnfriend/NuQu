"""The 32-start seed-control rung (2026-12-30).

The methods text quotes L=2 breadth runs at 16/64/256 starts; production uses 32. Guards:
  * `parse_seedctl_spec`: the optional `_s<seed>` suffix, no suffix = seed 0 (the original grid);
  * `compare_seed_control.load_groups` ignores replicate seed blocks, so the matched (L, n_runs)
    verdicts are exactly what they were;
  * `seed_breadth_summary.table`: the gap to the lowest run, and the shipped 293942 ladder gives
    1.48 MeV/site at 16 starts and 0 at 64/256 (the paragraph's numbers);
  * `submit_nb_seedcontrol.sh breadth32` queues the 12 shards with the stated seeds.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from misc import seed_breadth_summary as sb  # noqa: E402
from misc.compare_seed_control import load_groups  # noqa: E402
from misc.run_nb_convergence import parse_seedctl_spec  # noqa: E402


def test_parse_spec():
    assert parse_seedctl_spec("Dctl_uniform_L3_r64") == ("uniform", 3, 64, 0)
    assert parse_seedctl_spec("Dctl_prior_L2_r32_s1000") == ("prior", 2, 32, 1000)
    try:
        parse_seedctl_spec("Dctl_prior_L2_r32_x")
        assert False
    except SystemExit:
        pass


def _shard(d, arm, nr, seed, e8):
    sfx = f"_s{seed}" if seed else ""
    tag = "vacuuminit" if arm == "prior" else "uniforminit"
    json.dump({"seed_control_arm": arm,
               "seed_control_cfg": {"L": 2, "dim": 3, "A": 1, "N_f_list": [8], "core": 4000,
                                    "n_runs": nr, "seed": seed, "pt2": False},
               "rows": [{"N_f": 8, "E_var": e8, "N_per_mode": 0.04}]},
              open(os.path.join(d, f"study{'D' + arm}_L2d3A1_r{nr}{sfx}_{tag}.json"), "w"))


def test_replicates_do_not_enter_the_matched_verdicts_and_the_table_reads_them():
    d = tempfile.mkdtemp()
    try:
        _shard(d, "prior", 32, 0, 100.0)
        _shard(d, "uniform", 32, 0, 100.5)
        _shard(d, "prior", 32, 1000, 108.0)
        g = load_groups([d])
        assert set(g) == {(2, 32)} and g[(2, 32)]["prior"]["rows"][8]["E_var"] == 100.0
        ref, rows = sb.table(sb.load([d]), 2, 1e-3)[8]
        assert ref == 100.0
        assert [(nr, s, round(gps, 3), ok) for nr, s, _, _, gps, ok in rows] == \
            [(32, 0, 0.0, True), (32, 1000, 1.0, False)]
    finally:
        shutil.rmtree(d)


def test_shipped_ladder_gives_the_paragraph_numbers():
    dirs = glob.glob(os.path.join(_ROOT, "data", "classical", "*", "seed_control_293942"))
    if not dirs:
        return                                   # data/ is a separate private repo
    ref, rows = sb.table(sb.load(dirs), 2, 1e-3)[8]
    gaps = {nr: round(gps, 2) for nr, s, _, _, gps, _ in rows if s == 0}
    assert gaps == {16: 1.48, 64: 0.0, 256: 0.0} and abs(ref - 2425.9118) < 1e-4


def test_submit_breadth32():
    tmp = tempfile.mkdtemp()
    try:
        shutil.copy(os.path.join(_ROOT, "hpc", "nb_cutoff", "submit_nb_seedcontrol.sh"), tmp)
        os.makedirs(os.path.join(tmp, "bin"))
        stub = os.path.join(tmp, "bin", "condor_submit")
        open(stub, "w").write("#!/bin/sh\necho fake-submit $*\n")
        os.chmod(stub, 0o755)
        env = {**os.environ, "PATH": os.path.join(tmp, "bin") + os.pathsep + os.environ["PATH"]}
        p = subprocess.run(["sh", "submit_nb_seedcontrol.sh", "breadth32"], cwd=tmp, env=env,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        cdir = [x for x in os.listdir(tmp) if x.startswith("campaign_seedctl-")][0]
        rows = [ln.split() for ln in open(os.path.join(tmp, cdir, "shards.txt")) if ln.strip()]
        names = [r[0] for r in rows]
        assert len(names) == 12 and len(set(names)) == 12
        assert {"Dctl_prior_L2_r32", "Dctl_uniform_L2_r32", "Dctl_prior_L2_r16",
                "Dctl_prior_L2_r64"} <= set(names)
        for s in (1000, 2000, 3000, 4000):
            assert f"Dctl_prior_L2_r16_s{s}" in names and f"Dctl_prior_L2_r32_s{s}" in names
        for n in names:                           # every name parses; seed blocks never overlap
            arm, L, nr, seed = parse_seedctl_spec(n)
            assert L == 2 and nr in (16, 32, 64)
        seeds = sorted({parse_seedctl_spec(n)[3] for n in names})
        assert all(b - a >= 64 for a, b in zip(seeds, seeds[1:]))
        assert all(r[1:] == ["4G", "8"] for r in rows)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_seed_breadth32: PASS")
