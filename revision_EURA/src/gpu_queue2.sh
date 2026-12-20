#!/bin/sh
# Bài 1 revision GPU queue 2: G3 (frozen FMs at matched input size, official FMCIB scaling; augmented-feature probes), then G8
# (public LUNA25 baseline: released weights on NLST, then retrained under our 5 folds). One GPU job at a time. Resumable:
# finished outputs are skipped. Stops at the first failure. G5/G6 are NOT in this queue.
cd ~/paper_fm/revision_EURA
PY="nice -n 10 $HOME/paper_fm/venv/bin/python -I -u"
CPU="env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= nice -n 19 $HOME/paper_fm/venv/bin/python -I -u"
L=logs/queue2.log
say() { echo "$(date) $*" >> $L; }
fail() { say "FAILED $1"; exit 1; }
memok() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 6 ]; do say "waiting: < 6 GB RAM available"; sleep 120; done; }
gpufree() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done; }
ext() {  # model mm set [views]
  f=out/feats/$1_$([ $1 = fmcib ] && echo official || echo ctfm)_$2mm_$3$([ -n "$4" ] && echo _aug$4).npy
  [ -f $f ] && return 0; memok; gpufree; say "extract $f started"
  $PY src/rev_fm_extract.py --model $1 --mm $2 --set $3 ${4:+--views $4} >> logs/G3_extract.log 2>&1 || fail "extract $f"
  say "extract $f finished"; }
probe() {  # tag model featbase [augfile]
  [ -f preds/$1_oof.npy ] && return 0; memok; say "$1 probe started"
  $CPU src/rev_fm_probe.py --tag $1 --model $2 --feat out/feats/$3_luna25.npy --nlst out/feats/$3_nlst.npy ${4:+--train_aug $4} >> logs/$1.log 2>&1 || fail "$1"
  say "$1 probe finished"; }
say "queue2 started (pid $$)"
# ---- G3a: matched input sizes (FMCIB official scaling at 50 = re-extraction of the submitted arm)
for mm in 50 32 64; do ext fmcib $mm luna25; ext fmcib $mm nlst; done
for mm in 64 32 48; do ext ctfm $mm luna25; ext ctfm $mm nlst; done
# ---- G3b: 8 augmented views of every LUNA25 annotation at the native size
ext fmcib 50 luna25 8; ext ctfm 64 luna25 8
# ---- probes (CPU, niced; GPU idle meanwhile, ~1 h in total)
for mm in 50 32 64; do probe G3a_fmcib_off$mm fmcib fmcib_official_${mm}mm; done
for mm in 64 32 48; do probe G3a_ctfm_$mm ctfm ctfm_ctfm_${mm}mm; done
probe G3b_fmcib_aug8 fmcib fmcib_official_50mm out/feats/fmcib_official_50mm_luna25_aug8.npy
probe G3b_ctfm_aug8 ctfm ctfm_ctfm_64mm out/feats/ctfm_ctfm_64mm_luna25_aug8.npy
say "G3 done"
# ---- G8: pack blocks (disk only), released weights on NLST, then 5-fold retraining with the published recipe
for s in luna25 nlst; do [ -f out/cache/${s}_meta.npz ] || { memok; say "pack $s started"
  nice -n 19 ionice -c3 $HOME/paper_fm/venv/bin/python -I -u src/rev_g8_pack.py $s >> logs/G8_pack.log 2>&1 || fail "pack $s"; say "pack $s finished"; }; done
if [ ! -f preds/G8a_released_nlst.npy ]; then memok; gpufree; say "G8a_released started"
  $PY src/rev_luna25_baseline.py --mode released --tag G8a_released >> logs/G8a_released.log 2>&1 || fail G8a_released; say "G8a_released finished"; fi
if [ ! -f preds/G8b_luna25baseline_oof.npy ]; then memok; gpufree; say "G8b_luna25baseline started"
  $PY src/rev_luna25_baseline.py --mode cv --tag G8b_luna25baseline >> logs/G8b_luna25baseline.log 2>&1 || fail G8b_luna25baseline; say "G8b_luna25baseline finished"; fi
say "ALL DONE"
