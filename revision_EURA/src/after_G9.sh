#!/bin/bash
# After the G9 queue: average seeds, rescore primary + extra analyses, redraw figures, rebuild documents (CPU only).
set -e
cd ~/paper_fm/revision_EURA/src; PY=~/paper_fm/venv/bin/python; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
$PY -I rev_g9_ensemble.py
nice -n 10 $PY -I rev_primary.py
nice -n 10 $PY -I rev_primary_extra.py
cd ~/paper_fm/resub_EURA/figsrc; for f in fig_roc fig_calib_dca fig_robust fig_ablation; do $PY $f.py; done
cd ~/paper_fm/resub_EURA; for b in build_docx build_esm build_response build_cover; do $PY $b.py; done
echo AFTER_G9_DONE
