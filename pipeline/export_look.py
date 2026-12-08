#!/usr/bin/env python3
"""
Bake the preview look into a 32-bit float TIFF, so Photoshop shows what the previews show.

The look: per-channel black point at the 5th percentile of the sky (removes the sky pedestal and keeps the
background neutral), one common white scale (99.8th percentile - black point, max over channels, so the
colour ratios are not changed by the scale), then asinh(30 x) / asinh(30). Values above 1 (star cores,
bright meteors) are kept, not clipped: lower the exposure in Photoshop to see them.

Optionally meteors (linear, on black, with the extra star-colour gains of star_ca_fix.py) get their own
curve (meteor_look: brightest meteor -> 1, relative brightness and colour kept) and are added to the
stretched sky (= Linear Dodge in Photoshop). On the sky's curve every meteor would clip to the same white.

Usage:
  python export_look.py --sky SKY_linear_f32.tif [--meteors MET_linear_f32.tif [--meteor-soft 30]]
                        [--extra-gains starfix_extra_gains.json] [--out OUT_f32.tif] [--jpg]
                        [--meteor-layer METEORS_LOOK_f32.tif]
"""
import argparse, json

import cv2
import numpy as np
import tifffile


def look_params(sky, step=5):
    v = sky[::step, ::step].reshape(-1, 3)
    v = v[~np.isnan(v).any(1)]
    lo = np.percentile(v, 5, axis=0)
    span = float(np.max(np.percentile(v, 99.8, axis=0) - lo))
    return lo.astype(np.float32), span


def apply_look(img, lo, span, soft=30.0):
    x = np.clip((img - lo) / span, 0, None)
    return (np.arcsinh(x * soft) / np.arcsinh(soft)).astype(np.float32)


def meteor_look(met, soft=30.0, white_pct=99.995):
    """Meteors on their own curve, so they do not all clip to white on the sky's curve: luminance
    L -> asinh(soft L / Lw) / asinh(soft), Lw = the brightest meteor; colour ratios are kept. With soft=30 a
    meteor 16x fainter than the brightest ends at ~1/3 of its brightness, so relative brightness and the
    meteors' own colours stay visible."""
    L = met.mean(2)
    v = L[L > 0]
    Lw = float(np.percentile(v, white_pct)) if v.size else 1.0
    Lo = np.arcsinh(soft * np.clip(L, 0, None) / Lw) / np.arcsinh(soft)
    k = np.where(L > 1e-9, Lo / np.maximum(L, 1e-9), 0.0)
    return (met * k[..., None]).astype(np.float32), Lw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sky", required=True)
    ap.add_argument("--meteors", default=None)
    ap.add_argument("--extra-gains", default=None, help="JSON from star_ca_fix.py --gains-out (applied to meteors)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jpg", action="store_true", help="also write a 2000 px JPEG preview")
    ap.add_argument("--meteor-layer", default=None,
                    help="write the meteors as their own stretched layer (meteor_look: keeps relative brightness "
                         "and colour); blend with Linear Dodge (Add) or Screen, opacity sets the brightness")
    ap.add_argument("--meteor-soft", type=float, default=50.0, help="meteor curve strength (higher = faint ones brighter)")
    ap.add_argument("--meteor-scale", type=float, default=1.6,
                    help="brightness of the meteor layer (brightest meteor core = this; >1 is kept, not clipped)")
    ap.add_argument("--look-from", default=None,
                    help="*_LOOK_f32.json of another version: same black point and span (versions stay comparable)")
    a = ap.parse_args()
    sky = tifffile.imread(a.sky).astype(np.float32)
    if a.look_from:
        lj = json.load(open(a.look_from)); lo, span = np.array(lj["black_point_rgb"], np.float32), float(lj["span"])
    else:
        lo, span = look_params(sky)
    img = np.nan_to_num(sky)
    if a.meteors:
        met = np.nan_to_num(tifffile.imread(a.meteors).astype(np.float32))
        if a.extra_gains:
            met *= np.array(json.load(open(a.extra_gains))["extra_gains_rgb"], np.float32)
    out = apply_look(img, lo, span)
    if a.meteors:
        ml, Lw = meteor_look(met, a.meteor_soft)
        ml *= a.meteor_scale
        if a.meteor_layer:
            tifffile.imwrite(a.meteor_layer, ml, photometric="rgb")
            print("wrote", a.meteor_layer, "meteor white", round(Lw, 4))
        out = out + ml
    out[np.isnan(sky)] = np.nan
    dst = a.out or a.sky.replace("_linear_f32.tif", "_LOOK_f32.tif")
    tifffile.imwrite(dst, out, photometric="rgb")
    json.dump(dict(black_point_rgb=lo.tolist(), span=span, curve="asinh(30x)/asinh(30)",
                   meteors=a.meteors, meteor_curve=f"{a.meteor_scale} * asinh({a.meteor_soft}L/Lw)/asinh({a.meteor_soft})" if a.meteors else None),
              open(dst.replace(".tif", ".json"), "w"), indent=1)
    print("wrote", dst, "black", np.round(lo, 5), "span", round(span, 5))
    if a.jpg:
        im = (np.clip(np.nan_to_num(out), 0, 1) * 255).astype(np.uint8)[..., ::-1]
        w = 2000
        cv2.imwrite(dst.replace(".tif", ".jpg"), cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])),
                                                            interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
