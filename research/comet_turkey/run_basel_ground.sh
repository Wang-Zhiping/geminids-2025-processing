#!/bin/zsh
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 VECLIB_MAXIMUM_THREADS=1
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
while pgrep -f run_psd_chain2.sh >/dev/null; do sleep 20; done
date; python basel_ground_stack.py; date; echo DONE
