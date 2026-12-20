#!/bin/sh
# Restart the bài 1 revision GPU queue (resumable; finished tags are skipped) after bài 15 YOLO26n (queue3) is done. User order 19/12.
cd ~/paper_fm/revision_EURA
while [ ! -f ~/paper15/logs/queue3.done ]; do
  pgrep -f '^sh src/queue3.sh' >/dev/null || { echo "$(date) queue3 not running and not done; resume_after_yolo26 stopped" >> logs/queue.log; exit 1; }
  sleep 300; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
echo "$(date) bài 1 queue resumed after YOLO26n" >> logs/queue.log
exec sh src/gpu_queue.sh
