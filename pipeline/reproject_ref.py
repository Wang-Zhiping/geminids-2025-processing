#!/usr/bin/env python3
"""
Quick re-framing of a finished star-aligned stack to another reference time, re-using the stacked data (no new warp):
a canvas pixel of the new reference frame is mapped through the rotation chain to the old canvas and resampled once
(Lanczos). Sky that the old canvas never covered stays empty (alpha 0) - only a full re-stack fills it.

Usage: python reproject_ref.py --img OLD.tif [OLD2.tif ...] --canvas tmp/canvas.json --geometry geometry.npz
                               --new-ref WZP09398 --suffix _ref2302
Writes  <img without .tif><suffix>.tif  (float32 RGBA)  and a coverage report.
"""
import argparse, json

import cv2
import numpy as np
import tifffile

import meteor_composite as mc
from meteor_layer import pix_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", nargs="+", required=True); ap.add_argument("--canvas", required=True)
    ap.add_argument("--geometry", required=True); ap.add_argument("--new-ref", required=True)
    ap.add_argument("--suffix", required=True)
    a = ap.parse_args()
    cv = json.load(open(a.canvas)); L = cv["lens"]
    g = np.load(a.geometry); R = dict(zip([str(x) for x in g["names"]], g["R"]))
    mc.set_lens(L["k1"], L["k2"])
    F, CX, CY = 2 * L["focal_px"], 2 * L["cx"] + 0.5, 2 * L["cy"] + 0.5
    x0, y0, W, H = cv["canvas"]
    # new canvas pixel -> vector of the new reference camera -> old reference camera -> old canvas pixel
    mx, my = pix_map(R[cv["ref"]], R[a.new_ref], x0, y0, W, H, F, CX, CY)
    mx = (mx - x0).astype(np.float32); my = (my - y0).astype(np.float32)
    inside = (mx >= 0) & (my >= 0) & (mx <= W - 1) & (my <= H - 1)
    print(f"new reference {a.new_ref}: {100 * inside.mean():.1f}% of the new frame is covered by the old stack")
    for p in a.img:
        x = tifffile.imread(p).astype(np.float32)
        rgb = np.nan_to_num(x[..., :3]); al = x[..., 3] if x.shape[-1] == 4 else np.ones(x.shape[:2], np.float32)
        out = np.dstack([cv2.remap(rgb[..., c], mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                         for c in range(3)] +
                        [cv2.remap(np.nan_to_num(al), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)])
        out[~inside] = 0
        q = p[:-4] + a.suffix + ".tif"
        tifffile.imwrite(q, out.astype(np.float32), photometric="rgb", extrasamples=["unassalpha"])
        print("  ->", q)


if __name__ == "__main__":
    main()
