#!/bin/sh
# HOW MANY STARTS ARE ENOUGH? GROW EVERY START TO 256k (2026-12-30; A=1 ran as 340914, mode a8 added 2026-12-31).
#
# WHY. The classical-methods text says 16 starts fail and 64/256 agree, from the seed-control
# grid (L=2, A=1, a FIXED 4000-det core, the old pick-the-best-at-that-core ensemble). Production
# uses 32 starts in a different procedure: every start is grown to 16k, the lowest THERE is kept,
# and only that winner is grown on. This tests the production procedure at a real depth: the
# select stage is pushed to the top of the ladder (NUQU_PHASE0_SELECT_CORE = MAXCORE), so EVERY
# start is warm-grown 1k -> 256k and its energy recorded at every rung (rung 0's `phase0_select`).
# Nothing in the solver changes; this is the existing select lever at a larger core.
#
# WHAT IT GIVES (misc/start_count_test.py). 4 shards x 64 starts = 256 starts, disjoint seed
# blocks (shard s draws seeds 1000*s .. 1000*s+63). Within a shard the first 16 / 32 / 64 starts
# are EXACTLY the starts a production 16 / 32 / 64-start ensemble at that seed would draw, so for
# each block size we get (a) the production pick (lowest at 16k) and how far its 256k energy sits
# above the best any start reached, and (b) the best at 256k (what growing everything would give).
# Disjoint blocks: 16 of 16, 8 of 32, 4 of 64. Also: how many distinct 256k energies (basins)
# the starts land in, and how well the 16k ranking predicts the 256k one.
#
# SETTINGS = the production bare n_b=3 L=2 A=1 rows of 294251 (seed-fix gate): stratified inits,
# stride 1000, 4 3 1000 runner args, PT2 off (cap 1). Only the select core and the ladder top
# change. 256k, not 200k: rungs are 1000 * 2^k, and 256k is the rung production ladders record.
#
# COST (from 294251: 64 starts to 16k + growth to 131k took 15 min, ~1 GB). Each start grows
# single-threaded in a fork worker, ~30-45 min to 256k; 64 starts on 16 workers = 4 waves, ~2-3 h
# per shard. Memory: 16 workers at 256k plus 64 kept trails (~2.5 GB) -> 64 GB requested, doubling
# on a hold to a 256 GB cap. The select stage is not resumable mid-way, so a hold restarts the
# shard from scratch (cheap here).
#
# Run from $REPO/hpc/detsvsL/ ON THE PINNED SUBMIT NODE (ssh hep-submit), after the push:
#     cd /nfs_scratch/bfriend3/NuQu/NuQu && git fetch origin -q \
#         && git checkout <branch> && git reset --hard origin/<branch>
#     cd hpc/detsvsL && sh submit_start_count.sh
# Retrieve and read:
#     rsync -az --exclude '*.npz' hep:<shards dir>/ data/classical/$(date +%F)/start_count_<cluster>/
#     python -m misc.start_count_test --data data/classical/<date>/start_count_<cluster>
#
# MODE a8 (2026-12-31): `sh submit_start_count.sh a8`. A=1 (340914) came back trivial: all 256
# starts merged by 16k and were identical at 256k, so the count only mattered at <= 4k cores. At
# filling 1.0 (L=2, A=8) production starts are still spread at 16k (median ~20/site above the best,
# ~6 of 96 near it, 293963), and DMRG sits ~0.7/site below the bare A=8 E-infinity, so this is the
# case where the start count could matter. Same grid, A=8. Cost scaled from A=1 (2.6-4.2 h, 35-39 GB)
# by the ~3x per-rung wall of production A=8 vs A=1: ~8-12 h per shard. Memory: a single A=8 solve
# at 256k peaks ~5 GB (294246), x16 workers + trails -> 128 GB requested (doubling on a hold to the
# 256 GB cap). The select stage is not resumable, so a hold costs the whole shard: the request is
# sized to avoid one. Per-rung wall limit 48 h (the whole select stage is rung 0).
set -eu
MODE="${1:-a1}"
case "$MODE" in
  a1) A=1; MEM=64;  MAXRUNGSEC=86400;  TAG=startcount ;;
  a8) A=8; MEM=128; MAXRUNGSEC=172800; TAG=startcountA8 ;;
  *) echo "unknown mode $MODE (a1 | a8)" >&2; exit 2 ;;
esac
BASE="$(date +%Y%m%d-%H%M%S)-${TAG}"
QIS='requirements = (Machine == "qis1.hep.wisc.edu") || (Machine == "qis2.hep.wisc.edu") || (Machine == "qis3.hep.wisc.edu")'
SEEDS="${SEEDS:-0 1 2 3}"
P0RUNS="${P0RUNS:-64}"
MAXCORE="${MAXCORE:-256000}"
NRUNGS=9                                   # 1000 * 2^k, k = 0..8 -> 1k .. 256k
MAXHOLDS="${MAXHOLDS:-3}"
NB=3

ARGS='$(L) $(SEED) $(CAMP) $(FRAME) $(A) none $(MAXCORE) independent 4 3 1000 $(MAXRUNGSEC)'
ENVSTR='NUQU_DEEP_SOLVE=1 NUQU_WARM_GROW=1 NUQU_LADDER_NRUNS=1 NUQU_N_B=$(NB) NUQU_N_RUNGS=$(NRUNGS) NUQU_PT2_MAX_CORE=1 NUQU_PHASE0_RUNS=$(P0RUNS) NUQU_PHASE0_SEED_STRIDE=1000 NUQU_PHASE0_SELECT_CORE=$(MAXCORE) NUQU_PHASE0_INIT=stratified NUQU_PHASE0_WORKERS=$(CPUS)'
VARS="CAMP,FRAME,NB,L,A,SEED,MAXCORE,NRUNGS,P0RUNS,MEM,CPUS,MAXRUNGSEC,PRIO"

mkdir -p "campaign_${BASE}/logs"
G="campaign_${BASE}/grid.txt"; : > "$G"
for S in $SEEDS; do
  printf '%s %s %s %s %s %s %s %s %s %s %s %s %s\n' \
    "${BASE}-nb${NB}" bare "$NB" 2 "$A" "$S" "$MAXCORE" "$NRUNGS" "$P0RUNS" "$MEM" 16 "$MAXRUNGSEC" $(( 60 - S )) >> "$G"
done

cat > "campaign_${BASE}/startcount.sub" <<EOF
Executable              = ./run_frame_shard.sh
arguments               = ${ARGS}
environment             = "${ENVSTR}"
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_input_files    = run_frame_shard.sh
transfer_output_files   = ""
${QIS}
request_cpus            = \$(CPUS)
MEMCAP_MB               = $(( 256 * 1024 ))
NHOLDS                  = ifThenElse(isUndefined(NumHolds), 0, NumHolds)
MEMGROW_MB              = (\$(MEM) * 1024 * (1 + \$(NHOLDS)))
request_memory          = ifThenElse(\$(MEMGROW_MB) < \$(MEMCAP_MB), \$(MEMGROW_MB), \$(MEMCAP_MB))
periodic_release        = (HoldReasonCode == 34) && (NumHolds < ${MAXHOLDS})
on_exit_remove          = !((ExitBySignal == False) && (ExitCode == 3) && (NumJobStarts < 3))
request_disk            = 300M
JobPrio                 = \$(PRIO)
Output                  = campaign_${BASE}/logs/startcount_L\$(L)_A\$(A)_s\$(SEED).out
Error                   = campaign_${BASE}/logs/startcount_L\$(L)_A\$(A)_s\$(SEED).err
Log                     = campaign_${BASE}/logs/campaign.log
queue ${VARS} from ${G}
EOF
condor_submit "campaign_${BASE}/startcount.sub"
echo "${MODE}  A=${A}  LOGS=campaign_${BASE}  jobs=$(wc -l < "$G")"
echo "Shards: hpc/detsvsL/campaign_${BASE}-nb${NB}/shards/"
echo "Then: python -m misc.start_count_test --data data/classical/<date>/start_count_<cluster>"
exit 0
