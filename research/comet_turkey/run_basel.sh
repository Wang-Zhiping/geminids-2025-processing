#!/bin/zsh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10141017-彗星"; O="/Volumes/My Passport 1/basel2024_work"; FD="/Volumes/My Passport/comet_work/basel_frames"; mkdir -p "$FD"
files=(); for i in $(seq 1439 1968); do files+=("$R/WZP0$i.ARW"); done
skip=($(cat /private/tmp/claude-501/s/943032248979/scratchpad/basel_skip.txt))
flatraws=(); for i in $(seq 1439 12 1968); do flatraws+=("$R/WZP0$i.ARW"); done
date; [[ -f "$O/flat_basel_e50.npy" ]] || $P flat_tracked.py --raws "${flatraws[@]}" --out "$O/flat_basel_e50.npy" --comet-half 1530.6 1364.8 --n 45
# wait until the Turkey export chain has finished (CPU limit: half the machine)
while pgrep -f run_psd_chain.sh >/dev/null; do sleep 20; done
c=(--raws "${files[@]}" --ref WZP01700 --solve "/Volumes/My Passport 1/turkey2024/solve/WZP01700_solve.json" --work "$O" --tag bsl --frames-dir "$FD"
   --flat "$O/flat_basel_e50.npy" --hotmap "/Volumes/My Passport 1/turkey2024/work/hotmap_turkey.npy" --ground-w 4400 --no-comet-crop --workers 4
   --exclude-sky "${skip[@]}" --exclude-ground "${skip[@]}")
date; $P stack_tracked.py "${c[@]}" --phase warp
date; $P stack_tracked.py "${c[@]}" --phase cometfull
date; $P stack_tracked.py "${c[@]}" --phase stackp
date; echo DONE
