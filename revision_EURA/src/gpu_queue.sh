#!/bin/sh
# Bài 1 revision GPU queue: G1 (no aug), G2 (crop 50/64), G7 (learning curve). One job at a time. Resumable.
cd ~/paper_fm/revision_EURA
PY=~/paper_fm/venv/bin/python
run() { tag=$1; shift; [ -f preds/${tag}_oof.npy ] && return 0
  echo "$(date) $tag started" >> logs/queue.log
  $PY -u src/rev_cnn_ablation.py --tag $tag "$@" >> logs/$tag.log 2>&1 || { echo "$(date) FAILED $tag" >> logs/queue.log; exit 1; }
  echo "$(date) $tag finished" >> logs/queue.log; }
for s in 0 100 200; do run G1_none_s$s --aug none --seed $s; run G1_jit_s$s --aug jitter_only --seed $s; done
for s in 0 100 200; do run G2_c50_s$s --crop 50 --seed $s; run G2_c64_s$s --crop 64 --seed $s; done
for f in 0.1 0.25 0.5; do for s in 0 100 200; do run G7_f${f}_s$s --frac $f --seed $s; done; done
echo "$(date) ALL DONE" >> logs/queue.log
