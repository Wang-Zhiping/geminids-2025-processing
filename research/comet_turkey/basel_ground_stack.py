#!/usr/bin/env python3
"""Basel: ground layer only, from the selected frames (two frames left out: their files are unreadable on the NTFS disk)."""
import json, os, sys, time, numpy as np, cv2
sys.argv = [sys.argv[0]]
import stack_tracked as st
def main():
    O = "/Volumes/My Passport 1/basel2024_work"; FD = "/Volumes/My Passport/comet_work/basel_frames"
    geo = json.load(open(f"{O}/bsl/geometry.json")); use = set(json.load(open(f"{O}/frame_selection.json"))["use"]) - {"WZP01887", "WZP01888"}
    sel = [f for f in geo["frames"] if f["name"] in use and f.get("M_ground_full")]
    fl = [os.path.join(FD, f["name"] + "_ground.npy") for f in sel]; w = np.array([1 / f["noise"] ** 2 for f in sel])
    t0 = time.time(); img, cnt = st.stack_files_parallel(fl, w, workers=4)
    st.save_tif32(f"{O}/bsl/bsl_ground_p_linear32.tif", img); np.save(f"{O}/bsl/bsl_ground_p_count.npy", cnt)
    print(f"ground: {len(fl)} frames, {time.time() - t0:.0f}s, coverage {int(cnt.min())}-{int(cnt.max())}")


if __name__ == "__main__":
    main()