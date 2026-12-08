#!/usr/bin/env python3
"""
Transfer the H-alpha of the modified Nikon (35 mm, deep, red-sensitive) onto the wide Sony sky (16 mm, stock
camera, almost blind to H-alpha), so the wide field gets the red nebulae where the Nikon saw them.

  1. geometry: every Sony-canvas pixel -> Nikon-canvas pixel through the sky (Sony frame rotation in the
     Nikon star chain from sony_to_nikon.py, each camera its own lens model); the Nikon image is pre-blurred
     to the Sony pixel scale before resampling (no aliasing)
  2. H-alpha excess of the Nikon:  Ha = R - c*G   (c = R/G of the stars, i.e. continuum; after the star colour
     calibration c ~ 1), on a half-resolution grid, star residues removed (median of the star neighbourhood),
     background level 0
  3. Nikon -> Sony units: robust ratio of the star (high-pass) signal in G on the overlap
  4. weight: Nikon coverage, feathered over --feather px so there is no edge
  5. out:  Sony R += gain * weight * Ha   (one file per --gain), plus Ha map / coverage previews

Both inputs are linear float32, star-colour calibrated and background-flattened (star_color.py, bg_extract.py).

Usage:
  python ha_transfer.py --sony SONY_linear.tif --sony-canvas SONY_TMP/canvas.json --sony-geometry G.npz
        --cross cross_R.json --nikon NIKON_linear.tif --nikon-canvas NIKON_TMP/canvas.json
        --nikon-geometry G.npz [--gain 1 2] [--feather 300] --out OUT_PREFIX
"""
import argparse, json

import cv2
import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt, median_filter

import meteor_composite as mc
from meteor_layer import pix_map


def rotations(a):
    """Sony canvas reference frame and Nikon canvas reference frame as camera->sky rotations in the Nikon chain"""
    scv = json.load(open(a.sony_canvas)); ncv = json.load(open(a.nikon_canvas))
    gs = np.load(a.sony_geometry); RS = dict(zip([str(x) for x in gs["names"]], gs["R"]))
    gn = np.load(a.nikon_geometry); RN = dict(zip([str(x) for x in gn["names"]], gn["R"]))
    cr = json.load(open(a.cross)); RX = {k: np.array(v) for k, v in cr["R"].items()}
    sref = scv["ref"]
    if sref in RX:
        Rs = RX[sref]
    else:                                   # chain from the nearest cross-matched frame through the Sony star chain
        k = min((k for k in RX if k in RS), key=lambda k: abs(int(k[-5:]) - int(sref[-5:])))
        Rs = RX[k] @ RS[k].T @ RS[sref]
    return scv, ncv, Rs, RN[ncv["ref"]]


def main():
    ap = argparse.ArgumentParser()
    for k in ("sony", "sony-canvas", "sony-geometry", "cross", "nikon", "nikon-canvas", "nikon-geometry", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--gain", type=float, nargs="+", default=[1.0])
    ap.add_argument("--feather", type=float, default=300, help="Sony px over which the Nikon coverage fades in")
    ap.add_argument("--inset", type=float, default=150, help="Sony px of the Nikon frame edge left out (edge artefacts)")
    ap.add_argument("--ha-deg", type=int, default=3, help="degree of the residual red-gradient surface removed from Ha")
    a = ap.parse_args()
    scv, ncv, Rs, Rn = rotations(a)
    sL, nL = scv["lens"], ncv["lens"]
    sx0, sy0, SW, SH = scv["canvas"]; nx0, ny0, NW, NH = ncv["canvas"]
    sony = tifffile.imread(a.sony).astype(np.float32)[:SH, :SW]
    nik = tifffile.imread(a.nikon).astype(np.float32)
    # 1. map Sony canvas -> Nikon canvas
    mc.set_lens(sL["k1"], sL["k2"])
    src = dict(F=2 * nL["focal_px"], CX=2 * nL["cx"] + 0.5 - nx0, CY=2 * nL["cy"] + 0.5 - ny0, k1=nL["k1"], k2=nL["k2"])
    mx, my = pix_map(Rn, Rs, sx0, sy0, SW, SH, 2 * sL["focal_px"], 2 * sL["cx"] + 0.5, 2 * sL["cy"] + 0.5, src=src)
    scale = nL["focal_px"] / sL["focal_px"]                     # Nikon px per Sony px
    print(f"Nikon px per Sony px {scale:.2f}")
    valid_n = np.isfinite(nik[..., 1]) & (np.abs(nik).sum(2) > 0)
    nikf = np.dstack([cv2.GaussianBlur(np.where(valid_n, nik[..., c], 0), (0, 0), 0.5 * scale) for c in range(3)])
    wn = cv2.GaussianBlur(valid_n.astype(np.float32), (0, 0), 0.5 * scale)
    nikf /= np.maximum(wn, 1e-6)[..., None]
    sony_ok = np.isfinite(sony[..., 1])
    # 1b. the two star chains / lens models leave a few px: measure local shifts on the stars, fit a smooth field
    hpf = lambda x: np.clip(x - cv2.GaussianBlur(x, (0, 0), 5), 0, None)
    gS = hpf(np.where(sony_ok, sony[..., 1], 0))
    for it in range(2):
        gN = hpf(cv2.remap(nikf[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        covn = cv2.remap(valid_n.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        T = 512; pts = []; win = cv2.createHanningWindow((T, T), cv2.CV_32F)
        for y in range(0, SH - T + 1, T // 2):
            for x in range(0, SW - T + 1, T // 2):
                if covn[y:y + T, x:x + T].min() < 0.99 or sony_ok[y:y + T, x:x + T].mean() < 0.99:
                    continue
                a_, b_ = gS[y:y + T, x:x + T], gN[y:y + T, x:x + T]
                (dx, dy), r = cv2.phaseCorrelate(np.sqrt(b_), np.sqrt(a_), win)    # Sony(x) = Nikon(x - d)
                if r > 0.05 and abs(dx) < 40 and abs(dy) < 40:
                    pts.append((x + T / 2, y + T / 2, dx, dy, r))
        if len(pts) < 6:
            print("  too few tiles for the shift refinement:", len(pts)); break
        P = np.array(pts); X = (P[:, 0] / SW * 2 - 1); Y = (P[:, 1] / SH * 2 - 1)
        A = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], 1); keep = np.ones(len(P), bool)
        for _ in range(5):
            cx_, *_ = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None); cy_, *_ = np.linalg.lstsq(A[keep], P[keep, 3], rcond=None)
            res = np.hypot(A @ cx_ - P[:, 2], A @ cy_ - P[:, 3]); keep = res < max(3 * np.median(res[keep]), 0.5)
        print(f"  shift refinement {it}: {len(P)} tiles, median |d| {np.median(np.hypot(P[:, 2], P[:, 3])):.2f} px, "
              f"fit residual {np.median(res[keep]):.2f} px")
        gy, gx = np.mgrid[0:SH, 0:SW].astype(np.float32)
        Xn, Yn = gx / SW * 2 - 1, gy / SH * 2 - 1
        D = lambda c: (c[0] + c[1] * Xn + c[2] * Yn + c[3] * Xn * Xn + c[4] * Xn * Yn + c[5] * Yn * Yn).astype(np.float32)
        qx, qy = gx - D(cx_), gy - D(cy_); del gx, gy, Xn, Yn
        mx, my = cv2.remap(mx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), \
            cv2.remap(my, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        del qx, qy
    on = np.dstack([cv2.remap(nikf[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    for c in range(3)])
    cov = cv2.remap(valid_n.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.99
    both = cov & sony_ok
    print(f"Nikon covers {100 * both.sum() / max(sony_ok.sum(), 1):.1f}% of the Sony sky")
    if both.sum() < 1000:
        raise SystemExit("no overlap")
    # 3. units: star (high-pass) signal in G, Nikon vs Sony
    hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 6)
    gs_ = hp(np.nan_to_num(sony[..., 1])); gn_ = hp(on[..., 1])
    st = both & (gn_ > np.percentile(gn_[both], 99.5))
    k = float(np.median(gs_[st] / np.maximum(gn_[st], 1e-9)))
    # 2. H-alpha excess on a half grid
    c = float(np.median(hp(on[..., 0])[st] / np.maximum(gn_[st], 1e-9)))
    h = cv2.resize(on[..., 0] - c * on[..., 1], (SW // 2, SH // 2), interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(both.astype(np.float32), (SW // 2, SH // 2), interpolation=cv2.INTER_AREA) > 0.99
    stars = cv2.resize((gn_ > 4 * 1.4826 * np.median(np.abs(gn_[both]))).astype(np.uint8), (SW // 2, SH // 2),
                       interpolation=cv2.INTER_NEAREST)
    stars = cv2.dilate(stars, np.ones((7, 7), np.uint8)) > 0
    h = median_filter(np.where(m2, h, 0), size=3)
    ok = (m2 & ~stars).astype(np.float32)                       # stars (and their colour rings) filled from around
    fill = cv2.GaussianBlur(h * ok, (0, 0), 6) / np.maximum(cv2.GaussianBlur(ok, (0, 0), 6), 1e-6)
    h = np.where(stars, fill, h)
    h = cv2.GaussianBlur(h, (0, 0), 1.0)
    # residual red gradient of the Nikon (light pollution towards the horizon): low-order surface fitted to the
    # box medians, boxes brighter than the surface (nebulae) rejected
    B = 48; hh, ww = h.shape[0] // B, h.shape[1] // B
    bm = np.median(h[: hh * B, : ww * B].reshape(hh, B, ww, B).transpose(0, 2, 1, 3).reshape(hh, ww, -1), axis=2)
    bv = m2[: hh * B, : ww * B].reshape(hh, B, ww, B).mean(axis=(1, 3)) > 0.95
    yy, xx = np.mgrid[0:hh, 0:ww]; X = (xx[bv] + 0.5) / ww * 2 - 1; Y = (yy[bv] + 0.5) / hh * 2 - 1; V = bm[bv]
    A = np.stack([X ** i * Y ** j for i in range(a.ha_deg + 1) for j in range(a.ha_deg + 1 - i)], 1); keep = np.ones(len(V), bool)
    for _ in range(10):
        coef, *_ = np.linalg.lstsq(A[keep], V[keep], rcond=None); r = V - A @ coef
        sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        new = (r < 1.5 * sd) & (r > -3 * sd)
        if (new == keep).all():
            break
        keep = new
    gy2, gx2 = np.mgrid[0:h.shape[0], 0:h.shape[1]]
    Xf = (gx2 + 0.5) / (ww * B) * 2 - 1; Yf = (gy2 + 0.5) / (hh * B) * 2 - 1
    surf = sum(c_ * Xf ** i * Yf ** j for c_, (i, j) in zip(coef, [(i, j) for i in range(a.ha_deg + 1) for j in range(a.ha_deg + 1 - i)]))
    del gy2, gx2, Xf, Yf
    print(f"  Ha background: {keep.sum()}/{len(V)} boxes used, surface spread {np.ptp(surf[m2]) * k:.6f}")
    h = np.clip(h - surf, 0, None) * k
    h[~m2] = 0
    ha = cv2.resize(h, (SW, SH), interpolation=cv2.INTER_LINEAR)
    # 4. feathered weight
    d = distance_transform_edt(cv2.resize(m2.astype(np.uint8), (SW, SH), interpolation=cv2.INTER_NEAREST))
    w = np.clip((d - a.inset) / a.feather, 0, 1).astype(np.float32)
    w = w * w * (3 - 2 * w)                                       # smoothstep
    ha *= w
    print(f"continuum R/G of the Nikon stars c = {c:.3f}; Nikon->Sony scale k = {k:.4f}; "
          f"Ha p99 {np.percentile(ha[w > 0.5], 99):.5f} vs Sony sky p50 {np.nanpercentile(sony[..., 1], 50):.5f}")
    tifffile.imwrite(a.out + "_ha_layer_linear_f32.tif", ha.astype(np.float32))
    v = ha[w > 0.5]; im = (np.clip(ha / max(np.percentile(v, 99.5), 1e-9), 0, 1) ** 0.5 * 255).astype(np.uint8)
    cv2.imwrite(a.out + "_ha_layer_preview.jpg", cv2.resize(im, (2000, int(2000 * SH / SW)), interpolation=cv2.INTER_AREA))
    for g in a.gain:
        out = sony.copy(); out[..., 0] += g * ha
        tag = f"{a.out}_ha_x{g:g}"
        tifffile.imwrite(tag + "_linear_f32.tif", out, photometric="rgb")
        ok = np.isfinite(out[..., 1]); vv = out[ok]
        lo = np.percentile(vv, 5, axis=0); span = float(np.max(np.percentile(vv, 99.8, axis=0) - lo))
        dd = np.arcsinh(np.clip((out - lo) / span, 0, None) * 30) / np.arcsinh(30)
        im = (np.nan_to_num(np.clip(dd, 0, 1)) * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(tag + "_preview.jpg", cv2.resize(im, (2000, int(2000 * SH / SW)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(dict(sony=a.sony, nikon=a.nikon, coverage=float(both.sum() / max(sony_ok.sum(), 1)), continuum_c=c,
                   scale_k=k, feather=a.feather, gains=a.gain), open(a.out + "_ha_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
