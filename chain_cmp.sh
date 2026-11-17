#!/bin/bash
# FM vs CNN comparison runs, sequential on the T400
cd ~/paper_pathology/exp
PY=~/paper_fm/venv/bin/python
for s in 1 2; do $PY -u cv_luna25.py --tag cv_s$s --seed $((100*s)); done
cd ~/paper_fm
$PY -u ft_stage.py fmcib --epochs 15
$PY -u ft_stage.py ctfm --epochs 15
echo CHAIN_DONE
