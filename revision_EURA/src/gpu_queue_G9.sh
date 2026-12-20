#!/bin/bash
# G9 (user approved 20/12/2026): full fine-tuning of both FMs at 32 mm, 60 epochs, seeds 0/100/200 (per-fold seed = seed + k, as the CNN),
# wider trunk-LR grid on fold-0 inner validation (seed 0) that brackets the G5 optimum on both sides; seeds 100/200 reuse that LR.
cd ~/paper_fm/revision_EURA
PY=~/paper_fm/venv/bin/python
run() { echo "$(date '+%F %T') START $*" >> logs/queue_G9.log; $PY -I src/rev_fm_finetune.py "$@" >> logs/$4.log 2>&1; echo "$(date '+%F %T') END rc=$? $*" >> logs/queue_G9.log; }
for spec in "ctfm 1e-5,3e-5,1e-4,3e-4,1e-3" "fmcib 1e-6,3e-6,1e-5,3e-5,1e-4"; do
  set -- $spec; m=$1; g=$2; T=G9_${m}_full32
  run --model $m --tag ${T}_s0 --mode full --mm 32 --epochs 60 --seed 0 --grid $g --stage grid
  run --model $m --tag ${T}_s0 --mode full --mm 32 --epochs 60 --seed 0 --stage cv
  for s in 100 200; do
    run --model $m --tag ${T}_s$s --mode full --mm 32 --epochs 60 --seed $s --lr_json preds/${T}_s0_lr.json --stage cv
  done
done
echo "$(date '+%F %T') ALL DONE" >> logs/queue_G9.log
