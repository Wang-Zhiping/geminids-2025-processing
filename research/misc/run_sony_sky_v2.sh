#!/bin/zsh
# v2: same as run_sony_sky.sh plus --refine (residual shift field against a reference image; the 16 mm chain/lens
# model left 20-80 px far from the reference time, so the v1 stacks are smeared)
set -e
cd "/data/code/astro-sky-processing/pipeline/"
PY=python
A="/data/raw/A7C2"; S="/data/meteor_work/claude_sony"; O="$S/sky"; L="/data/meteor_work/sky_layers"
C=(--hot "$O/hotmap_sony.npy" --flat "$O/flat_sony16.npy" --exclude "$S/sony_meteors.txt" --exp 15 --masks "$O/masks_t0.15" --workers 3)
echo "== A2 warp $(date)"
$PY sky_stack.py warp --work "$S/composite_16mm" --dirs "$A/10051213" --segments WZP09358:WZP09982 --ref WZP09664 --tmp "$O/tmp_A2" --lens "$S/composite_16mm/cross_R.json" --refine "$O/refG_A.npy" "${C[@]}"
$PY sky_stack.py bgfit --tmp "$O/tmp_A2" --deg 2 --workers 3
echo "== A2 stack $(date)"
$PY sky_stack.py stack --tmp "$O/tmp_A2" --first WZP09358 --last WZP09982 --name sony_A_2251-0134_v2 --out "$L" --frame-bg
echo "== B2 reference $(date)"
until [ -f "$O/tmp_B/WZP00836.json" ] && [ -f "$O/tmp_B/WZP00840.json" ]; do sleep 60; done
B5=(); for n in WZP00834 WZP00835 WZP00836 WZP00837 WZP00839 WZP00840 WZP00841; do [ -f "$O/tmp_B/$n.npy" ] && grep -q '"ok": true' "$O/tmp_B/$n.json" && B5+=$n; done
$PY sky_stack.py refimage --tmp "$O/tmp_B" --frames "${B5[@]}" --out "$O/refG_B.npy"
echo "== B2 warp $(date)"
$PY sky_stack.py warp --work "$S/composite_16p8mm" --dirs "$A/10251214" --segments WZP00588:WZP01300 --ref WZP00838 --tmp "$O/tmp_B2" --lens "$S/composite_16p8mm/cross_R.json" --refine "$O/refG_B.npy" "${C[@]}"
$PY sky_stack.py bgfit --tmp "$O/tmp_B2" --deg 2 --workers 3
echo "== B2 stack (two variants) $(date)"
$PY sky_stack.py stack --tmp "$O/tmp_B2" --first WZP00588 --last WZP00799 --name sony_B_0309-0405_moonless_v2 --out "$L" --frame-bg
$PY sky_stack.py stack --tmp "$O/tmp_B2" --first WZP00588 --last WZP01300 --name sony_B_0309-0615_all_v2 --out "$L" --frame-bg
echo "== all done $(date)"
