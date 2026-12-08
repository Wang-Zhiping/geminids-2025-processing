#!/usr/bin/env python3
"""
Brightness/colour scale between two cameras for meteor pieces, from the stars both see.

A meteor is a short event: the signal it leaves does not depend on the exposure time, only on the
instrument (aperture, pixel scale, QE, ISO gain, white balance). Stars give that instrument factor:
flux per second. The src camera (no flat field) vignettes, so every star's ratio is stored with its
radius in the src frame (per_star), for a vignetting fit over several frames (sony_vignette.py). So the scale that puts a src-camera meteor piece (already resampled onto the canvas grid)
into canvas-camera units is, per colour channel,

    r = (F_dst / t_dst) / (F_src / t_src)

with F = aperture flux of the same stars measured on the same canvas pixels (the src frame resampled
onto the dst reference frame with its cross-camera rotation, so both fluxes are per canvas pixel).

Usage:
  python sony_flux_match.py --canvas canvas.json --dst-raw NKO_6883.NEF --dst-work NIKON_W --hot H --flat F
                            --src-raw WZP.ARW --src-work SONY_W --cross SONY_W/cross_R.json --out r.json
"""
import argparse, json, os

import cv2
import numpy as np

import meteor_composite as mc
from landscape_stack import raw_info
from meteor_layer import pix_map, remap3
from sky_stack import develop, _cached


def aperture(img, xy, r=10, r1=14, r2=20):
    out = []
    r2i = int(np.ceil(r2)); yy, xx = np.mgrid[-r2i:r2i + 1, -r2i:r2i + 1]; d = np.hypot(xx, yy)
    ap, an = d <= r, (d >= r1) & (d <= r2)
    H, W = img.shape[:2]
    for x, y in xy:
        xi, yi = int(round(x)), int(round(y))
        if xi - r2i < 0 or yi - r2i < 0 or xi + r2i >= W or yi + r2i >= H:
            out.append([np.nan] * 3); continue
        cut = img[yi - r2i:yi + r2i + 1, xi - r2i:xi + r2i + 1]
        if np.isnan(cut).any():
            out.append([np.nan] * 3); continue
        bg = np.median(cut[an], axis=0)
        out.append((cut[ap] - bg).sum(0))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canvas", required=True); ap.add_argument("--dst-raw", required=True)
    ap.add_argument("--dst-work", required=True); ap.add_argument("--hot"); ap.add_argument("--flat")
    ap.add_argument("--src-raw", required=True); ap.add_argument("--src-work", required=True)
    ap.add_argument("--cross", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ap", type=float, nargs=3, default=[10, 14, 20], help="aperture radius, annulus in/out (canvas px)")
    a = ap.parse_args()
    cvj = json.load(open(a.canvas)); LD = cvj["lens"]; cj = json.load(open(a.cross)); LS = cj["lens"]
    dname = os.path.splitext(os.path.basename(a.dst_raw))[0]; sname = os.path.splitext(os.path.basename(a.src_raw))[0]
    assert dname == cvj["ref"], "dst raw must be the canvas reference frame"
    exD = json.load(open(os.path.join(a.dst_work, "exif.json"))); exS = json.load(open(os.path.join(a.src_work, "exif.json")))
    gd = np.load(cj["dst_geometry"]); Rref = dict(zip([str(x) for x in gd["names"]], gd["R"]))[dname]
    Rs = np.array(cj["R"][sname])
    # dst reference frame (same develop as the meteor pieces: hot pixels + flat)
    imgD, _ = develop(a.dst_raw, raw_info(a.dst_raw), _cached(a.hot), _cached(a.flat))
    H, W = imgD.shape[:2]
    F, CX, CY = 2 * LD["focal_px"], 2 * LD["cx"] + 0.5, 2 * LD["cy"] + 0.5
    # src frame resampled onto the dst frame's pixels
    imgS, _ = develop(a.src_raw, raw_info(a.src_raw), None, None)
    src = dict(F=2 * LS["focal_px"], CX=2 * LS["cx"] + 0.5, CY=2 * LS["cy"] + 0.5, k1=LS["k1"], k2=LS["k2"])
    mc.set_lens(LD["k1"], LD["k2"])
    mx, my = pix_map(Rs, Rref, 0, 0, W, H, F, CX, CY, src=src)
    onD = remap3(imgS, mx, my, cv2.INTER_LINEAR)
    del imgS
    st = np.load(os.path.join(a.dst_work, "cache", dname + "_stars.npy"))
    xy = 2 * st[:, :2] + 0.5
    fD, fS = aperture(imgD, xy, *a.ap), aperture(onD, xy, *a.ap)
    def unsat(img):                     # 7x7 peak below 80% of the channel's clip level (white x WB gain)
        lim = 0.8 * np.nanmax(img, axis=(0, 1))
        pk = [np.nanmax(img[int(round(y)) - 3:int(round(y)) + 4, int(round(x)) - 3:int(round(x)) + 4], axis=(0, 1))
              if 3 <= x < W - 4 and 3 <= y < H - 4 else lim + 1 for x, y in xy]
        return (np.array(pk) < lim).all(1)
    ok = np.isfinite(fD).all(1) & np.isfinite(fS).all(1) & (fD > 0).all(1) & (fS > 0).all(1) & unsat(imgD) & unsat(onD)
    tD, tS = float(exD[dname][2]), float(exS[sname][2])
    ratio = (fD[ok] / tD) / (fS[ok] / tS)
    r = (fD[ok] / tD).sum(0) / (fS[ok] / tS).sum(0)          # ratio of sums: unbiased by the src noise
    mad = 1.4826 * np.median(np.abs(ratio - r), axis=0) / np.sqrt(ok.sum())
    # where each star sits in the src frame (radius from the centre, for the src lens' vignetting)
    sx = np.array([mx[int(round(y)), int(round(x))] if 0 <= x < W and 0 <= y < H else np.nan for x, y in xy])
    sy = np.array([my[int(round(y)), int(round(x))] if 0 <= x < W and 0 <= y < H else np.nan for x, y in xy])
    rho = np.hypot(sx - src["CX"], sy - src["CY"]) / np.hypot(src["CX"], src["CY"])
    res = dict(src_frame=sname, per_star=dict(ratio_rgb=ratio.tolist(), rho=rho[ok].tolist(),
                                             flux_dst_per_s=(fD[ok] / tD).tolist(), flux_src_per_s=(fS[ok] / tS).tolist(),
                                             src_xy=np.column_stack([sx, sy])[ok].tolist()), dst_frame=dname, t_src=tS, t_dst=tD, stars=int(ok.sum()),
               scale_rgb=r.tolist(), scale_err_rgb=mad.tolist(),
               note="multiply src meteor pieces (resampled onto the canvas) by scale_rgb -> dst camera units")
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_star'}))


if __name__ == "__main__":
    main()
