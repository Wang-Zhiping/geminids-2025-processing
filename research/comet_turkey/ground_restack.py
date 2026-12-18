#!/usr/bin/env python3
"""
Re-stack the ground from the per-frame ground files with some frames left out (e.g. a person standing in the scene),
same weighting as stack_tracked.py (1/noise^2, clipped mean), then deconvolve it with the motion kernel of the frames
actually used (ground_deconv.py). Writes TAG_ground_NAME_linear32.tif and TAG_ground_NAME_rl10_linear32.tif.

Usage: ground_restack.py WORK TAG FRAMES_DIR NAME --exclude WZP0... [--iters 10]
"""
import argparse, json, os, sys, numpy as np, tifffile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from stack_tracked import stack_files_parallel
from ground_deconv import motion_kernel, rl
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("tag"); ap.add_argument("frames"); ap.add_argument("name")
    ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args(); wd = os.path.join(a.work, a.tag)
    o1 = os.path.join(wd, f"{a.tag}_ground_{a.name}_linear32.tif"); o2 = os.path.join(wd, f"{a.tag}_ground_{a.name}_rl{a.iters}_linear32.tif")
    for o in (o1, o2):
        if os.path.exists(o): sys.exit(f"{o} exists: never overwrite")
    geo = json.load(open(os.path.join(wd, "geometry_p_stacked.json")))
    sel = [f for f in geo["frames"] if f["name"] not in set(a.exclude) and f.get("M_ground_full") is not None
           and os.path.exists(os.path.join(a.frames, f["name"] + "_ground.npy"))]
    print(f"ground frames used: {len(sel)} ({sel[0]['name']}..{sel[-1]['name']}), exposure {sum(f['exp'] for f in sel):.0f} s; left out {len(a.exclude)}")
    fl = [os.path.join(a.frames, f["name"] + "_ground.npy") for f in sel]; w = np.array([1 / f["noise"] ** 2 for f in sel])
    g, cnt = stack_files_parallel(fl, w, workers=4)
    tifffile.imwrite(o1, g.astype(np.float32), photometric="rgb", compression="zlib"); print("written", o1)
    k, info = motion_kernel(sel, 0.9); print(info)
    g = np.nan_to_num(g.astype(np.float32)); off = np.float32(max(0.0, -float(g.min())) + 1e-3)
    d = np.dstack([rl(g[..., c] + off, k, a.iters) - off for c in range(3)]).astype(np.float32)
    tifffile.imwrite(o2, d, compression="zlib"); print("written", o2)


if __name__ == "__main__":
    main()
