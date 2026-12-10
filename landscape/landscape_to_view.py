#!/usr/bin/env python3
"""
Put a landscape stack (fixed tripod, landscape_stack.py) onto a star-aligned sky view, as its own layer at the
view's pixel grid, so it can be dropped straight onto the sky in Photoshop.

The sky view is star-aligned (sky fixed), the ground turns with time. At time T the landscape camera saw the sky
through rotation R_land(T) (a star-aligned keyframe of the landscape segment near T), so a view pixel maps to the
landscape frame by  v_land = R_land(T)^T R_ref v_view ; the ground then sits exactly where it was against the
stars at T (no free hand placement).

Same treatment as the sky of the view: flat field, star-colour gains x extra gains, the view's LOOK curve
(asinh, black point and span of the sky).

Outputs (view size, straight alpha = skyline cut-out):
  <out>_16bit.png          16-bit RGBA, LOOK (sRGB): drop into Photoshop, blend Normal
  <out>_32bit_linear.tif   float32 RGBA, LOOK values stored as linear light (as the other 32-bit deliveries)
  <out>_preview.jpg        layer over the sky preview

Usage:
  python landscape_to_view.py --land LAND_rgba_f32.tif --flat flat.npy --canvas canvas.json --geometry geometry.npz
         --time-frame NKO_7350 --rect-x0 -229 --size 6750 4028 --gains star_color.json --extra-gains extra.json
         --look view_LOOK.json [--exposure 1.0] [--sky-preview sky.jpg] --out OUT
"""
import argparse, json

import cv2
import numpy as np
import tifffile

import meteor_composite as mc
from meteor_layer import pix_map, remap3


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--land", required=True); ap.add_argument("--flat")
    ap.add_argument("--canvas"); ap.add_argument("--geometry")
    ap.add_argument("--time-frame", help="star-aligned keyframe of the landscape segment at time T")
    ap.add_argument("--no-warp", action="store_true",
                    help="keep the landscape in its own frame (free creative placement in Photoshop, not star-matched)")
    ap.add_argument("--uncut", action="store_true",
                    help="also write the whole frame without the skyline cut-out (16-bit TIFF + 32-bit), to mask by hand")
    ap.add_argument("--rect-x0", type=float, default=0); ap.add_argument("--rect-y0", type=float, default=0)
    ap.add_argument("--size", type=int, nargs=2, help="view width height (not with --no-warp)")
    ap.add_argument("--gains", required=True); ap.add_argument("--extra-gains", required=True)
    ap.add_argument("--look", required=True, help="the sky's *_LOOK_f32.json (black point, span)")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--ground-look", action="store_true",
                    help="the ground gets its own black point, snow white balance and a gentler curve (it is far "
                         "darker than the sky glow, so the sky's black point would clip it to a silhouette)")
    ap.add_argument("--snow-white", type=float, default=0.85, help="--ground-look: LOOK level of the bright snow")
    ap.add_argument("--sky-preview"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    land = tifffile.imread(a.land).astype(np.float32)
    rgb, alpha = np.nan_to_num(land[..., :3]), np.nan_to_num(land[..., 3])
    if a.flat:                                       # CFA flat -> per-pixel (2x2 mean), as the sky frames
        f = np.load(a.flat).astype(np.float32); H, W = f.shape
        f = cv2.resize(f.reshape(H // 2, 2, W // 2, 2).mean((1, 3)), (W, H), interpolation=cv2.INTER_LINEAR)
        rgb /= f[..., None]
    rgb *= np.array(json.load(open(a.gains))["gains_rgb"], np.float32)
    rgb *= np.array(json.load(open(a.extra_gains))["extra_gains_rgb"], np.float32) * a.exposure
    if a.no_warp:
        on, al = rgb, np.clip(alpha, 0, 1); h, w = al.shape; mx = my = None
    else:
        cv = json.load(open(a.canvas)); L = cv["lens"]
        g = np.load(a.geometry); R = dict(zip([str(x) for x in g["names"]], g["R"]))
        F, CX, CY = 2 * L["focal_px"], 2 * L["cx"] + 0.5, 2 * L["cy"] + 0.5
        mc.set_lens(L["k1"], L["k2"])
        w, h = a.size
        mx, my = pix_map(R[a.time_frame], R[cv["ref"]], a.rect_x0, a.rect_y0, w, h, F, CX, CY)
        on = remap3(rgb, mx, my, cv2.INTER_LANCZOS4)
        al = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    on = np.nan_to_num(on); al = np.clip(al, 0, 1)
    lk = json.load(open(a.look)); bp = np.array(lk["black_point_rgb"], np.float32); span = float(lk["span"])
    if a.ground_look:
        gp = on[al > 0.5]
        bp = np.percentile(gp, 0.5, axis=0).astype(np.float32)
        Lg = (gp - bp).sum(1); snow = gp[Lg >= np.percentile(Lg, 98)] - bp
        wb = (snow.mean() / snow.mean(0)).astype(np.float32)            # bright snow -> neutral
        on = (on - bp) * wb; bp = np.zeros(3, np.float32)
        k = 8.0; top = float(np.percentile((gp - (gp.min(0))).dot(np.ones(3)) / 3, 99.5))
        span = top * k / np.sinh(a.snow_white * np.arcsinh(k)); K = k
        print("ground look: black", np.round(np.percentile(gp, 0.5, axis=0), 5), "snow wb", np.round(wb, 3))
    else:
        K = 30.0
    look = np.arcsinh(K * np.clip(on - bp, 0, None) / span) / np.arcsinh(K)
    if a.uncut:
        from PIL import ImageCms
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        tifffile.imwrite(a.out + "_uncut_16bit.tif", (np.clip(look, 0, 1) * 65535 + 0.5).astype(np.uint16),
                         photometric="rgb", extratags=[(34675, "B", len(icc), icc, True)])
        tifffile.imwrite(a.out + "_uncut_32bit_linear.tif", srgb_decode(look), photometric="rgb")
    look[al <= 0] = 0
    rgba = np.dstack([look, al]).astype(np.float32)
    u = (np.clip(rgba, 0, 1) * 65535 + 0.5).astype(np.uint16)
    cv2.imwrite(a.out + "_16bit.png", u[..., [2, 1, 0, 3]])
    tifffile.imwrite(a.out + "_32bit_linear.tif", np.dstack([srgb_decode(look), al]).astype(np.float32),
                     photometric="rgb", extrasamples=["unassalpha"])
    if a.sky_preview:
        sky = cv2.imread(a.sky_preview)[..., ::-1].astype(np.float32) / 255
        comp = sky * (1 - al[..., None]) + np.clip(look, 0, 1) * al[..., None]
        cv2.imwrite(a.out + "_preview.jpg", (comp * 255 + 0.5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    ys, xs = np.nonzero(al > 0.5)
    print(f"ground covers {100 * (al > 0.5).mean():.1f}% of the view; top of ground row {ys.min()}; "
          f"median ground level (LOOK) {np.median(look[al > 0.5], 0).round(3)}")
    if mx is None:
        json.dump(dict(land=a.land, no_warp=True, ground_look=a.ground_look, snow_white=a.snow_white),
                  open(a.out + "_info.json", "w"), indent=1)
        return
    # view columns along the bottom edge without landscape data (camera frame edge)
    inside = (mx >= 0) & (mx < land.shape[1] - 1) & (my >= 0) & (my < land.shape[0] - 1)
    cols = np.nonzero(~inside[-1])[0]
    print("bottom-row columns outside the landscape frame:", (cols.min(), cols.max()) if len(cols) else None)
    json.dump(dict(land=a.land, time_frame=a.time_frame, exposure=a.exposure, look=a.look, ground_look=a.ground_look, snow_white=a.snow_white, size=[w, h],
                   rect_origin=[a.rect_x0, a.rect_y0]), open(a.out + "_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
