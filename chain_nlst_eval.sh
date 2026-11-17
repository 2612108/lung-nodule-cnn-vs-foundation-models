#!/bin/bash
# GPU queue part 2: after the FM/CNN comparison and the NLST download finish, run the NLST external validation
cd ~/paper_fm
until grep -q CHAIN_DONE chain_cmp.log && grep -q FETCH_DONE ~/nlst/fetch_ct.log; do sleep 60; done
venv/bin/python -u nlst_prep.py > nlst_eval.log 2>&1 && venv/bin/python -u nlst_eval.py >> nlst_eval.log 2>&1
echo NLST_EVAL_DONE >> nlst_eval.log
