#!/bin/zsh
# After both comet layers: star, comet-crop and ground layers for 35 mm and 50 mm (with flat), in the same frame dirs.
set -e
# at most half the machine (8 cores): 4 workers, one thread each
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10641020"; S="/Volumes/My Passport 1/turkey2024/solve"
until grep -q DONE "$O/run_b50_comet.log" 2>/dev/null; do sleep 30; done
f35=(); for i in $(seq 2524 2558); do f35+=("$R/WZP0$i.ARW"); done
c35=(--raws "${f35[@]}" --ref WZP02545 --solve "$S/WZP02545_solve.json" --work "$O" --tag a35 --frames-dir /Volumes/DATA/turkey2024_tmp/a35_frames
     --exclude-sky WZP02524 WZP02525 WZP02526 --exclude-ground WZP02524 WZP02525 WZP02526 WZP02533 WZP02540 WZP02557 WZP02558)
date; $P stack_tracked.py "${c35[@]}" --hotmap "$O/hotmap_turkey.npy" --flat "$O/flat_e35f14.npy" --workers 4 --no-comet-crop --ground-w 4400 --phase warp
date; $P stack_tracked.py "${c35[@]}" --phase stackp
f50=(); for i in $(seq 2559 2652); do f50+=("$R/WZP0$i.ARW"); done
c50=(--raws "${f50[@]}" --ref WZP02600 --solve "$S/WZP02600_solve.json" --work "$O" --tag b50f --frames-dir /Volumes/DATA/turkey2024_tmp/b50_frames
     --exclude-sky WZP02646 --exclude-ground WZP02645 WZP02646 WZP02647 WZP02649 WZP02652)
date; $P stack_tracked.py "${c50[@]}" --hotmap "$O/hotmap_turkey.npy" --flat "$O/flat_e50f18.npy" --workers 4 --no-comet-crop --ground-w 4400 --phase warp
date; $P stack_tracked.py "${c50[@]}" --phase stackp
date; echo DONE
