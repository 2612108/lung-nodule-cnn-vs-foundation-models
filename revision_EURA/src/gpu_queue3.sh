#!/bin/sh
# Bài 1 revision GPU queue 3: G5 (full fine-tuning) and G6 (CT-FM LoRA), src/rev_fm_finetune.py. One GPU job at a time.
# 1. Waits for queue2 (PID 1557121) to exit; runs only if logs/queue2.log ends with "ALL DONE" (FAILED or anything else -> exit, nothing run).
# 2. 1-epoch benchmarks on a 512-sample subset for each arm (batch 16; on failure batch 8, then batch 8 + gradient checkpointing);
#    the working batch size is stored in out/bench/<arm>.bs and used for that arm's runs.
# 3. G5 FMCIB full: LR grid on fold 0 -> 5 folds; G6 CT-FM LoRA: LR grid -> 5 folds; G5 CT-FM full only if the flag file RUN_G5_CTFM exists.
# Resumable: finished outputs are skipped. Stops at the first failure.
cd ~/paper_fm/revision_EURA
PY="nice -n 10 $HOME/paper_fm/venv/bin/python -I -u"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
L=logs/queue3.log
Q2PID=1557121
say() { echo "$(date) $*" >> $L; }
fail() { say "FAILED $1"; exit 1; }
memok() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 6 ]; do say "waiting: < 6 GB RAM available"; sleep 120; done; }
gpufree() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done; }

say "queue3 started (pid $$); waiting for queue2 (pid $Q2PID)"
while [ -d /proc/$Q2PID ] && grep -q gpu_queue2 /proc/$Q2PID/cmdline 2>/dev/null; do sleep 120; done
last=$(grep -E "ALL DONE|FAILED|queue2 started" logs/queue2.log | tail -1)
case "$last" in
  *"ALL DONE"*) say "queue2 finished: $last" ;;
  *FAILED*) say "queue2 FAILED ($last); queue3 exits without running anything"; exit 1 ;;
  *) say "queue2 exited without ALL DONE (last status line: '$last'); queue3 exits without running anything"; exit 1 ;;
esac
mkdir -p out/bench

bench() {  # arm model mode
  [ -f out/bench/$1.bs ] && return 0
  for opt in "16" "8" "8 --gc"; do
    bs=${opt%% *}; gc=$(echo "$opt" | grep -o -- "--gc")
    memok; gpufree; say "bench $1 bs $bs $gc started"
    if $PY src/rev_fm_finetune.py --model $2 --mode $3 --tag bench_$1 --bench 512 --bs $bs $gc >> logs/G5G6_bench.log 2>&1; then
      echo "$opt" > out/bench/$1.bs; say "bench $1 bs $bs $gc: $(grep BENCH logs/G5G6_bench.log | tail -1)"; return 0
    fi
    say "bench $1 bs $bs $gc failed (see logs/G5G6_bench.log)"
  done
  fail "bench $1 (no batch size fits)"; }

job() {  # tag model mode stage arm
  case $4 in grid) [ -f preds/$1_lr.json ] && return 0 ;; cv) [ -f preds/$1_oof.npy ] && return 0 ;; esac
  opt=$(cat out/bench/$5.bs); bs=${opt%% *}; gc=$(echo "$opt" | grep -o -- "--gc")
  memok; gpufree; say "$1 $4 started (bs $bs $gc)"
  $PY src/rev_fm_finetune.py --model $2 --mode $3 --tag $1 --stage $4 --bs $bs $gc >> logs/$1.log 2>&1 || fail "$1 $4"
  say "$1 $4 finished: $(tail -1 logs/$1.log)"; }

bench fmcib_full fmcib full
bench ctfm_lora ctfm lora
bench ctfm_full ctfm full
# ---- G5 FMCIB full fine-tuning: LR grid on fold 0, then the 5 folds (fold 0 reused from the grid run of the chosen LR)
job G5_fmcib_full fmcib full grid fmcib_full
job G5_fmcib_full fmcib full cv fmcib_full
say "G5 FMCIB done"
# ---- G6 CT-FM LoRA (rank 8, last two levels)
job G6_ctfm_lora ctfm lora grid ctfm_lora
job G6_ctfm_lora ctfm lora cv ctfm_lora
say "G6 done"
# ---- G5 CT-FM full fine-tuning, only if approved via the flag file
if [ -f RUN_G5_CTFM ]; then
  job G5_ctfm_full ctfm full grid ctfm_full
  job G5_ctfm_full ctfm full cv ctfm_full
  say "G5 CT-FM done"
else
  say "G5 CT-FM skipped (no RUN_G5_CTFM flag file)"
fi
say "ALL DONE"
