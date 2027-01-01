#!/bin/sh
# TRACED PRODUCTION RUN FOR THE TRIMCI CYCLE FIGURE (2026-12-31).
#
# WHY. figures/fig1/trimci_cycle/DATA_REQUEST.md wants real expand -> trim iterations on our
# lattice model, showing how the core's nucleon arrangement changes. A laptop replay of 293963
# (data/classical/2026-12-31/trimci_trace_293963_A4_s0) answered the hypotheses, but it is only
# production to within round-off (start 20 is 6.5 MeV off at 1k; 293963 predates the pinned
# toolchain). This runs a FRESH production shard with tracing on, so every start IS a
# production start by construction: misc/run_frame_shard.py with NUQU_TRACE=1 wraps the real
# growing_ladder call in misc/trimci_trace.traced(), and each forked select worker streams its
# own start's iterations to disk. The stage functions are wrapped, not changed, so the shard is
# bit-identical to an untraced one (tests/test_trimci_trace.py; end-to-end off/on smoke).
#
# SETTINGS = the production bare n_b=3 L=2 A=4 rows of 293963 (submit_nb3_Asweep.sh): 32
# stratified starts, seed stride 1000, select at 16k, 4 select workers, PT2 on (cap 1024000),
# runner args `independent 4 3 1000`. Only the ladder top changes: 64k (select 1k..16k + two
# grow rungs of the winner), since the figure is about the cycle, not the deep limit.
# Seeds 0 and 1 (disjoint start blocks 0..31 and 1000..1031). Seed 0 draws the same starts as
# 293963 s0, so its per-start energies are a direct check of the earlier laptop replay.
#
# OUTPUT. Shards: campaign_<BASE>-nb3/shards/bare_L2d3_A4_s<seed>.json (normal shard JSON).
# Traces:  campaign_<BASE>-nb3/trace/bare_L2d3_A4_s<seed>/
#   start<seed>_r<rung>_it<NN>.npz + start<seed>.jsonl   each select start, every iteration
#   grow_r<rung>_it<NN>.npz + grow.jsonl                  the winner past 16k
#   pools (pool_ferm/pool_bos) saved at rungs NUQU_TRACE_FULL_RUNGS = 1000 2000 16000;
#   decoder and bit layout: misc/trimci_trace.py.
#
# COST. 293963's L=2 select stage ran ~40 min on 4 workers at < 2 GB; PT2 at 64k (~223 ext/det, ~700 B/ext) needs ~10 GB; tracing adds the npz
# writes. Expect ~1 h per shard, ~300-400 MB of trace per seed on NFS. 32 GB requested (the production L=2 request). No
# resume (NUQU_RESUME=0): the select stage is not resumable, and a restarted job moves the old
# trace aside and re-runs from scratch, so a trace is always one continuous run.
#
# Run from $REPO/hpc/detsvsL/ ON THE PINNED SUBMIT NODE (ssh hep-submit), after the push:
#     cd /nfs_scratch/bfriend3/NuQu/NuQu && git fetch origin -q \
#         && git checkout <branch> && git reset --hard origin/<branch>
#     cd hpc/detsvsL && sh submit_trimci_trace.sh
# Retrieve:
#     rsync -az --exclude '*.core.npz' hep:<campaign dir>/{shards,trace} data/classical/<date>/trimci_trace_<cluster>/
set -eu
BASE="$(date +%Y%m%d-%H%M%S)-trimcitrace"
QIS='requirements = (Machine == "qis1.hep.wisc.edu") || (Machine == "qis2.hep.wisc.edu") || (Machine == "qis3.hep.wisc.edu")'
SEEDS="${SEEDS:-0 1}"
NB=3
A=4
MAXCORE=64000
NRUNGS=7                                    # 1000 * 2^k, k = 0..6 -> 1k .. 64k
P0RUNS=32
P0W=4
PT2CAP=1024000
MEM=32
CPUS=4
MAXRUNGSEC=14400

ARGS='$(L) $(SEED) $(CAMP) bare $(A) none $(MAXCORE) independent 4 3 1000 $(MAXRUNGSEC)'
ENVSTR='NUQU_DEEP_SOLVE=1 NUQU_WARM_GROW=1 NUQU_LADDER_NRUNS=1 NUQU_N_B=$(NB) NUQU_N_RUNGS=$(NRUNGS) NUQU_PT2_MAX_CORE=$(PT2CAP) NUQU_PHASE0_RUNS=$(P0RUNS) NUQU_PHASE0_SEED_STRIDE=1000 NUQU_PHASE0_SELECT_CORE=16000 NUQU_PHASE0_INIT=stratified NUQU_PHASE0_WORKERS=$(P0W) NUQU_RESUME=0 NUQU_TRACE=1 NUQU_TRACE_FULL_RUNGS=1000_2000_16000'
VARS="CAMP,NB,L,A,SEED,MAXCORE,NRUNGS,P0RUNS,P0W,PT2CAP,CPUS,MAXRUNGSEC"

mkdir -p "campaign_${BASE}/logs"
G="campaign_${BASE}/grid.txt"; : > "$G"
for S in $SEEDS; do
  printf '%s %s %s %s %s %s %s %s %s %s %s %s\n' \
    "${BASE}-nb${NB}" "$NB" 2 "$A" "$S" "$MAXCORE" "$NRUNGS" "$P0RUNS" "$P0W" "$PT2CAP" "$CPUS" "$MAXRUNGSEC" >> "$G"
done

cat > "campaign_${BASE}/trace.sub" <<EOF
Executable              = ./run_frame_shard.sh
arguments               = ${ARGS}
environment             = "${ENVSTR}"
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_input_files    = run_frame_shard.sh
transfer_output_files   = ""
${QIS}
request_cpus            = \$(CPUS)
request_memory          = ${MEM}G
on_exit_remove          = !((ExitBySignal == False) && (ExitCode == 3) && (NumJobStarts < 3))
request_disk            = 300M
JobPrio                 = 50
Output                  = campaign_${BASE}/logs/trace_L\$(L)_A\$(A)_s\$(SEED).out
Error                   = campaign_${BASE}/logs/trace_L\$(L)_A\$(A)_s\$(SEED).err
Log                     = campaign_${BASE}/logs/campaign.log
queue ${VARS} from ${G}
EOF
condor_submit "campaign_${BASE}/trace.sub"
echo "trimcitrace  LOGS=campaign_${BASE}  jobs=$(wc -l < "$G")"
echo "Shards: hpc/detsvsL/campaign_${BASE}-nb${NB}/shards/   Traces: hpc/detsvsL/campaign_${BASE}-nb${NB}/trace/"
exit 0
