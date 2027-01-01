#!/bin/sh
# BARE VS SQUEEZED GROUND-STATE CORES AT EVERY RUNG, FOR THE FRAME-OPTIMIZATION FIGURE (2027-01-01).
#
# WHY. figures/fig1/frame_opt/DATA_REQUEST.md wants the real ground-state wavefunction in the bare
# and the squeezed frame, at every ladder rung, so the figure can compare the two at the SAME core
# size as well as at their final sizes. Production shards keep only the LAST rung's core (the
# resume checkpoint), so these re-run the matching production shards with NUQU_KEEP_RUNG_CORES=1
# (misc/run_frame_shard.py, output only, default off): every rung's core goes to
# <campaign>/rungcores/<shard>/r<core>.npz, and frame.json records the per-mode squeeze (r*, phi)
# the gaussian frame applies. The solve is unchanged (end-to-end off/on smoke: identical shard JSON).
#
# CELLS = the production shards, verbatim (submit_nb3_Asweep.sh / submit_nb3_Asweep_squeeze.sh):
#   bare      L=2,3  A=0 (294246's bare refs), A=4 (293963)   32 starts
#   gaussian  L=2,3  A=0, A=4 (294246)                        16 L starts (32 at L=2, 48 at L=3)
#   all: n_b=3, stratified starts, select at 16k, ladder 1k -> 1,024k, runner args
#   `independent 4 3 1000`; L=2: PT2 to 1,024k, 32 GB, 4 cpus/workers; L=3: PT2 to 512k, 128 GB,
#   8 cpus/workers. Seeds 0 and 1. The cluster reproduces production bit for bit (340916 == 293963
#   s0), so each shard's energies must match its production original exactly; SUMMARY checks it.
#
# COST (production walls): L=2 0.6-2.1 h, L=3 3.8-5.7 h per shard; 16 shards. Rung cores add
# ~50-100 MB per shard on NFS (~1.5 GB total).
#
# Run from $REPO/hpc/detsvsL/ ON THE PINNED SUBMIT NODE (ssh hep-submit), after the push:
#     cd /nfs_scratch/bfriend3/NuQu/NuQu && git fetch origin -q \
#         && git checkout <branch> && git reset --hard origin/<branch>
#     cd hpc/detsvsL && sh submit_frame_opt_cores.sh
# Retrieve:
#     rsync -az hep:<campaign dir>/{shards,rungcores} data/classical/<date>/frame_opt_cores_<cluster>/
set -eu
BASE="$(date +%Y%m%d-%H%M%S)-frameoptcores"
QIS='requirements = (Machine == "qis1.hep.wisc.edu") || (Machine == "qis2.hep.wisc.edu") || (Machine == "qis3.hep.wisc.edu")'
SEEDS="${SEEDS:-0 1}"
NB=3
MEMCAP_GB="${MEMCAP_GB:-768}"
MAXHOLDS="${MAXHOLDS:-4}"

ARGS='$(L) $(SEED) $(CAMP) $(FRAME) $(A) none $(MAXCORE) independent 4 3 1000 $(MAXRUNGSEC)'
ENVSTR='NUQU_DEEP_SOLVE=1 NUQU_WARM_GROW=1 NUQU_LADDER_NRUNS=1 NUQU_N_B=$(NB) NUQU_N_RUNGS=11 NUQU_PT2_MAX_CORE=$(PT2CAP) NUQU_PHASE0_RUNS=$(P0RUNS) NUQU_PHASE0_SEED_STRIDE=1000 NUQU_PHASE0_SELECT_CORE=16000 NUQU_PHASE0_INIT=stratified NUQU_PHASE0_WORKERS=$(P0W) NUQU_KEEP_RUNG_CORES=1'
VARS="CAMP,FRAME,NB,L,A,SEED,MAXCORE,PT2CAP,MEM,CPUS,MAXRUNGSEC,PRIO,P0W,P0RUNS"

sizing_for_L() {   # MAXCORE PT2CAP MEM(GB) CPUS MAXRUNGSEC P0W  (= the production A-sweeps)
  case "$1" in
    2) echo "1024000 1024000 32  4 14400 4" ;;
    3) echo "1024000 512000  128 8 21600 8" ;;
    *) echo "ERROR unknown L=$1" >&2; exit 1 ;;
  esac
}
starts() {   # $1=frame $2=L: bare refs and 293963 use 32; the squeeze arm 16 L (capped at 64)
  if [ "$1" = "bare" ]; then echo 32; else n=$(( 16 * $2 )); [ "$n" -gt 64 ] && n=64; echo "$n"; fi
}

mkdir -p "campaign_${BASE}/logs"
G="campaign_${BASE}/grid.txt"; : > "$G"
for FR in bare gaussian; do
  for LL in 2 3; do
    set -- $(sizing_for_L "$LL")
    for A in 0 4; do
      for S in $SEEDS; do
        printf '%s %s %s %s %s %s %s %s %s %s %s %s %s %s\n' "${BASE}-nb${NB}" "$FR" "$NB" "$LL" "$A" "$S" \
          "$1" "$2" "$3" "$4" "$5" $(( 60 - 10 * (LL - 2) - S )) "$6" "$(starts "$FR" "$LL")" >> "$G"
      done
    done
  done
done

cat > "campaign_${BASE}/cores.sub" <<EOF
Executable              = ./run_frame_shard.sh
arguments               = ${ARGS}
environment             = "${ENVSTR}"
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_input_files    = run_frame_shard.sh
transfer_output_files   = ""
${QIS}
request_cpus            = \$(CPUS)
MEMCAP_MB               = $(( MEMCAP_GB * 1024 ))
NHOLDS                  = ifThenElse(isUndefined(NumHolds), 0, NumHolds)
MEMGROW_MB              = (\$(MEM) * 1024 * (1 + \$(NHOLDS)))
request_memory          = ifThenElse(\$(MEMGROW_MB) < \$(MEMCAP_MB), \$(MEMGROW_MB), \$(MEMCAP_MB))
periodic_release        = (HoldReasonCode == 34) && (NumHolds < ${MAXHOLDS})
on_exit_remove          = !((ExitBySignal == False) && (ExitCode == 3) && (NumJobStarts < 3))
request_disk            = 2560M
JobPrio                 = \$(PRIO)
Output                  = campaign_${BASE}/logs/cores_\$(FRAME)_L\$(L)_A\$(A)_s\$(SEED).out
Error                   = campaign_${BASE}/logs/cores_\$(FRAME)_L\$(L)_A\$(A)_s\$(SEED).err
Log                     = campaign_${BASE}/logs/campaign.log
queue ${VARS} from ${G}
EOF
condor_submit "campaign_${BASE}/cores.sub"
echo "frameoptcores  LOGS=campaign_${BASE}  jobs=$(wc -l < "$G")"
echo "Shards: hpc/detsvsL/campaign_${BASE}-nb${NB}/shards/   Rung cores: hpc/detsvsL/campaign_${BASE}-nb${NB}/rungcores/"
exit 0
