#!/bin/bash
# G10 (user approved 21/12/2026, item 3 of the reviewer audit): learning curve for the fully fine-tuned FMs under the G9 protocol
# (32 mm, 60 epochs, seeds 0/100/200, per-fold seed = seed + k), training on 10/25/50% of the training participants with the SAME
# participant subsamples as the CNN G7 arm; inner validation unchanged; LR fixed to the G9 choice (no new grid).
cd ~/paper_fm/revision_EURA
PY=~/paper_fm/venv/bin/python
run() { echo "$(date '+%F %T') START $*" >> logs/queue_G10.log; $PY -I src/rev_fm_finetune.py "$@" >> logs/$4.log 2>&1; echo "$(date '+%F %T') END rc=$? $*" >> logs/queue_G10.log; }
for m in ctfm fmcib; do
  for f in 0.1 0.25 0.5; do
    for s in 0 100 200; do
      run --model $m --tag G10_${m}_f${f}_s$s --mode full --mm 32 --epochs 60 --seed $s --frac $f --lr_json preds/G9_${m}_full32_s0_lr.json --stage cv
    done
  done
done
echo "$(date '+%F %T') ALL DONE" >> logs/queue_G10.log
