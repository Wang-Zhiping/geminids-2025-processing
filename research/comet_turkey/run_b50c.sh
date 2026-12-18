#!/bin/zsh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10641020"; S="/Volumes/My Passport 1/turkey2024/solve"
files=(); for i in $(seq 2559 2652); do files+=("$R/WZP0$i.ARW"); done
cloudy=(); for i in $(seq 2607 2652); do cloudy+=("WZP0$i"); done
c=(--raws "${files[@]}" --ref WZP02600 --solve "$S/WZP02600_solve.json" --work "$O" --tag b50c --frames-dir /Volumes/DATA/turkey2024_tmp/b50_frames
   --exclude-sky "${cloudy[@]}" --exclude-ground WZP02645 WZP02646 WZP02647 WZP02649 WZP02652)
date; $P stack_tracked.py "${c[@]}" --phase cometfull
date; $P stack_tracked.py "${c[@]}" --phase stackp
date; echo DONE
