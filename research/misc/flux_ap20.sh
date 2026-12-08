run(){ python sony_flux_match.py --ap 20 26 34 --canvas "/data/meteor_work/sky_tmp_nikon_0242_0404/canvas.json" --dst-raw "/data/raw/D600/DCIM/610ND600/NKO_6883.NEF" --dst-work "/data/meteor_work/claude_nikon_composite" --hot "/data/meteor_work/calibration/hotmap_nikon.npy" --flat "/data/meteor_work/calibration/flat_nikon.npy" --src-raw "/data/raw/A7C2/$3/$2.ARW" --src-work "/data/meteor_work/claude_sony/composite_$1" --cross "/data/meteor_work/claude_sony/composite_$1/cross_R.json" --out "/data/meteor_work/claude_sony/flux_ap20/$2.json" 2>&1 | grep -v Warn | tail -1 | cut -c1-200; }
run 16mm WZP09546 10051213; run 16mm WZP09649 10051213; run 16mm WZP09834 10051213; run 16mm WZP09951 10051213
run 16mm WZP00057 10251214; run 16mm WZP00143 10251214; run 16mm WZP00290 10251214
run 16p7mm WZP00438 10251214; run 16p7mm WZP00546 10251214
run 16p8mm WZP00645 10251214; run 16p8mm WZP00831 10251214; run 16p8mm WZP00959 10251214
echo FLUXDONE
