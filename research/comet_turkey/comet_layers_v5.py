#!/usr/bin/env python3
"""
Layers of a tracked comet picture, after the pattern of landscape/final_meteor_layers.py (Geminids 2025):
  sky without the comet  +  comet dust part (Linear Dodge)  +  comet ion part (Linear Dodge)  +  ground (cut out)
  + hidden: whole comet on black, the original sky glow (moon, horizon), ground uncut.
Writes 16-bit TIFFs, 32-bit TIFFs (sRGB-decoded, additive layers as decoded differences, see landscape/f32tiff.py),
a JPG of the sum and a NEW layered 16-bit PSD in OUT (never into an existing file).

Inputs (from stack_tracked.py): WORK/TAG/{TAG}_star_p_linear32.tif, {TAG}_cometfull_linear32.tif,
{TAG}_ground_p_linear32.tif, skymask_ref_half.png, geometry.json; FRAMES/REF_bg16.npy.

Dust / ion split: by colour only. Each comet pixel (colour smoothed over ~8 px) is written as a sum of a dust colour
(measured on the inner coma, reflected sunlight) and a fixed blue CO+ colour, with non-negative weights; the ion
fraction is applied to the comet layer. This is a colour decomposition, not a measurement of the plasma tail.

Usage: comet_layers_v5.py WORK TAG FRAMES REF OUT --comet-layer DIR --anti DX DY [--ground-file TIF] [--title T]
v5: comet layer from comet_layer_check.py; sky = star stack minus the smeared comet; no ring, LS, band or flatten corrections (they drew circles).
"""
import argparse, json, os, sys
import numpy as np, cv2, tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "landscape"))
from f32tiff import w32, w32_add  # noqa: E402


def lum(x):
    return x.mean(axis=2)


def mad(v):
    v = v[np.isfinite(v)]; return float(1.4826 * np.median(np.abs(v - np.median(v))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("tag"); ap.add_argument("frames"); ap.add_argument("ref"); ap.add_argument("out")
    ap.add_argument("--title", default=""); ap.add_argument("--ion-rgb", nargs=3, type=float, default=[0.25, 0.55, 1.0])
    ap.add_argument("--anti", nargs=2, type=float, required=True, help="antisolar direction on the sensor (dx dy)")
    ap.add_argument("--dust-spot", nargs=3, type=float, action="append", default=[], help="X Y R (full px) of a dust shadow to divide out; repeatable")
    ap.add_argument("--comet-gain", type=float, default=2.0, help="extra comet brightness in the boost layer (linear factor)")
    ap.add_argument("--sky-black", type=float, default=0.3, help="background darker by this many noise units (0 = as before)")
    ap.add_argument("--star-reduce", type=float, default=0.05, help="stars fainter by this fraction (0 = as stacked)")
    ap.add_argument("--glow", type=float, default=0.6, help="moonlit sky from the camera picture, fraction shown (layer opacity)")
    ap.add_argument("--ground-level", type=float, default=0.5, help="ground brightness relative to the camera picture (1 = same; lower suits a dark sky)")
    ap.add_argument("--comet-layer", required=True, help="folder with 彗星图层_线性_32bit.tif from comet_layer_check.py (upright, 140 px cut)")
    ap.add_argument("--ellip-vignette", action="store_true", help="leftover vignetting as an off-centre elliptical profile + plane (ellip_vignette.py) instead of the circle round the frame centre")
    ap.add_argument("--flatten-starless", type=float, default=0, help="sigma (full px) of a starless large-scale flattening of the sky layer (0 = off)")
    ap.add_argument("--tree-glow-fill", action="store_true", help="near the horizon, the sky round the tree (and its smear) gets the glow interpolated sideways at the same height above the ridge")
    ap.add_argument("--sky-override", default="", help="upright 32-bit sky layer (sRGB-decoded, as delivered) to use as the sky layer, e.g. from sky_tree_glow_fix.py")
    ap.add_argument("--ground-rgba", default="", help="upright 16-bit RGBA ground layer (display RGB + alpha), e.g. from ground_matte.py; replaces the draft cut-out")
    ap.add_argument("--ground-file", default="", help="ground stack to use instead of TAG_ground_p_linear32.tif (e.g. a deconvolved one)")
    ap.add_argument("--k", type=float, default=3.0, help="asinh softness in noise units (larger = gentler)")
    a = ap.parse_args()
    wd = os.path.join(a.work, a.tag); os.makedirs(a.out, exist_ok=True); P = lambda n: os.path.join(a.out, n)
    for n in ("最终合成_分层.psd",):
        if os.path.exists(P(n)): sys.exit(f"{P(n)} exists: choose a new OUT, never overwrite")
    geo = json.load(open(os.path.join(wd, "geometry.json")))
    hx, hy = geo["comet_ref_half"]; cx, cy = 2 * hx + 0.5, 2 * hy + 0.5
    excl_sky = set(geo.get("exclude_sky", []))
    star = np.nan_to_num(tifffile.imread(os.path.join(wd, f"{a.tag}_star_p_linear32.tif")).astype(np.float32))
    H, W = star.shape[:2]
    comet = np.nan_to_num(tifffile.imread(os.path.join(wd, f"{a.tag}_cometfull_linear32.tif")).astype(np.float32))
    bg = cv2.resize(np.load(os.path.join(a.frames, a.ref + "_bg16.npy")), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    # dust shadows on the sensor (fixed on the sensor, so in both stacks at the same place within a few px):
    # inside a disc, divide by the ratio of the star-free sky to its surroundings; shadows only (ratio <= 1)
    for dx_, dy_, dr_ in a.dust_spot:
        q = 4; Lq = cv2.medianBlur(cv2.resize(star.mean(2), (W // q, H // q), interpolation=cv2.INTER_AREA), 5)
        yq, xq = np.mgrid[0:H // q, 0:W // q]; dq = np.hypot(xq * q - dx_, yq * q - dy_)
        out = ((dq > dr_) & (dq < 2.2 * dr_)).astype(np.float32)
        sig = dr_ / q / 2
        clean = cv2.GaussianBlur(Lq * out, (0, 0), sig) / np.maximum(cv2.GaussianBlur(out, (0, 0), sig), 1e-6)
        for _ in range(3):                                                  # fill the disc from outside inwards
            fill = (dq <= dr_).astype(np.float32)
            clean = np.where(fill > 0, cv2.GaussianBlur(clean, (0, 0), sig), clean)
        # measured shadow, then a smooth elliptical model fitted to it (the shadow is elliptical; stars and the
        # comet tail crossing it are outliers for the robust fit)
        from scipy.optimize import least_squares
        meas = cv2.GaussianBlur(Lq, (0, 0), 2) / np.maximum(clean, 1e-6)
        win = dq < 2.0 * dr_; xs_, ys_, ms_ = xq[win] * q, yq[win] * q, meas[win]
        def model(pp, x, y):
            A, x0, y0, a1, b1, th, pw = pp
            u = (x - x0) * np.cos(th) + (y - y0) * np.sin(th); v = -(x - x0) * np.sin(th) + (y - y0) * np.cos(th)
            return 1 - A * np.exp(-((u / a1) ** 2 + (v / b1) ** 2) ** pw)
        p0 = [max(1 - float(np.percentile(ms_, 2)), 0.01), dx_, dy_, dr_ * 0.8, dr_ * 0.6, 0.0, 1.0]
        fit = least_squares(lambda pp: model(pp, xs_, ys_) - ms_, p0, loss="soft_l1", f_scale=0.01,
                            bounds=([0, dx_ - dr_, dy_ - dr_, 20, 20, -np.pi, 0.5], [0.4, dx_ + dr_, dy_ + dr_, 2 * dr_, 2 * dr_, np.pi, 4]))
        ratio = model(fit.x, xq * q, yq * q).astype(np.float32)
        print(f"  dust shadow model: depth {100 * fit.x[0]:.1f}%, centre ({fit.x[1]:.0f}, {fit.x[2]:.0f}), axes {fit.x[3]:.0f} x {fit.x[4]:.0f} px, angle {np.degrees(fit.x[5]):.0f} deg, exponent {fit.x[6]:.2f}")
        rf = cv2.resize(ratio.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
        star = star / rf; comet = comet / rf
        print(f"dust spot at ({dx_:.0f}, {dy_:.0f}) r {dr_:.0f}: deepest {100 * (1 - ratio.min()):.1f}% removed")
    S = star - bg; C = comet - bg                                           # both without the sky glow
    skyh = cv2.imread(os.path.join(wd, "skymask_ref_half.png"), 0) > 0
    sky = cv2.resize(skyh.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    skysoft = cv2.GaussianBlur(sky, (0, 0), 6)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); rhead = np.hypot(xx - cx, yy - cy)

    # ---- leftover vignetting ring: the flat model (r^2, r^4, r^6) plus the per-frame degree-2 background leave a
    # radial residual of a few % of the sky. Measured on the stacked sky (stars out, comet region out), fitted as a
    # smooth function of the distance from the optical centre, removed from the star and the comet stack alike.
    ad0 = np.array(a.anti, float); ad0 /= np.linalg.norm(ad0)
    q8 = 8; Sq = cv2.resize(S, (W // q8, H // q8), interpolation=cv2.INTER_AREA)
    Sq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Sq[..., c]), 5) for c in range(3)])
    yq, xq = np.mgrid[0:H // q8, 0:W // q8]; xq = (xq + .5) * q8; yq = (yq + .5) * q8
    rq = np.hypot(xq - W / 2, yq - H / 2) / np.hypot(W / 2, H / 2)
    rh = np.hypot(xq - cx, yq - cy); cq = ((xq - cx) * ad0[0] + (yq - cy) * ad0[1]) / np.maximum(rh, 1)
    okq = (cv2.resize(sky, (W // q8, H // q8)) > 0.99) & ~((cq > np.cos(np.radians(35))) | (rh < 600) | ((cq < -np.cos(np.radians(10))) & (rh < 1600)))
    edges = np.linspace(0, 1.0, 41); rc = 0.5 * (edges[1:] + edges[:-1])
    rr = np.hypot(xx - W / 2, yy - H / 2) / np.hypot(W / 2, H / 2)
    ring = np.zeros_like(S); ring_report = []
    for c in range(3):
        med = np.array([np.median(Sq[..., c][okq & (rq >= lo) & (rq < hi)]) if (okq & (rq >= lo) & (rq < hi)).sum() > 30 else np.nan
                        for lo, hi in zip(edges[:-1], edges[1:])])
        cnt = np.array([(okq & (rq >= lo) & (rq < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])], float)
        ok = np.isfinite(med); A = np.stack([rc ** k for k in range(0, 9, 2)], 1)          # even polynomial up to r^8
        coef, *_ = np.linalg.lstsq(A[ok] * np.sqrt(cnt[ok])[:, None], med[ok] * np.sqrt(cnt[ok]), rcond=None)
        prof = sum(coef[k] * rr ** (2 * k) for k in range(5)).astype(np.float32)
        ring[..., c] = prof - float(np.median(prof))                                         # no change of the mean level
        ring_report.append([float(v) for v in med])
    lvl = float(np.median(bg[..., 1]))
    print("leftover ring (G, % of sky) before:", " ".join(f"{100 * v / lvl:+.1f}" for v in ring_report[1][::4]))
    if a.ellip_vignette:
        import ellip_vignette
        ring, ev_info = ellip_vignette.fit(S, sky, a.comet_layer)
    S = S - ring      # radial, centred on the optical axis: the lens's leftover vignetting (cannot draw circles round the head)

    # ---- other large-scale leftovers in the sky (horizon glow, haze) that the per-frame degree-2 fit cannot follow:
    # star-free sky, comet region left out (wide wedge), filled from around and smoothed over ~200 px; subtracted
    # from both stacks in the sky only.
    Sq = cv2.resize(S, (W // q8, H // q8), interpolation=cv2.INTER_AREA)
    Sq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Sq[..., c]), 5) for c in range(3)])
    okw = (cv2.resize(sky, (W // q8, H // q8)) > 0.99) & ~((cq > np.cos(np.radians(40))) | (rh < 700) | ((cq < -np.cos(np.radians(12))) & (rh < 1800)))
    okw = cv2.erode(okw.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    LS = np.zeros_like(Sq)
    for c in range(3):
        num = cv2.GaussianBlur(Sq[..., c] * okw, (0, 0), 25); den = cv2.GaussianBlur(okw, (0, 0), 25)
        LS[..., c] = num / np.maximum(den, 1e-3)
    LS = cv2.resize(LS, (W, H), interpolation=cv2.INTER_CUBIC) * skysoft[..., None]
    LS -= np.median(LS[sky > 0.99], 0)
    print("large-scale sky leftovers removed: G range", f"{100 * float(np.percentile(LS[..., 1][sky > 0.99], 1)) / lvl:+.1f}% .. {100 * float(np.percentile(LS[..., 1][sky > 0.99], 99)) / lvl:+.1f}% of sky")
    pass              # (LS no longer subtracted: its masked fill drew arcs)  # comet stack only (horizon glow under the head); the sky layer gets its own correction later
    sub = S[::5, ::5, 1]; sk = cv2.resize(sky, (sub.shape[1], sub.shape[0])) > 0.99
    n = mad(np.diff(sub, axis=1)[sk[:, 1:] & sk[:, :-1]]) / np.sqrt(2)
    print(f"noise (G, star stack) {n:.5f}")

    # ---- stars out of the comet stack: mask from the star stack, fill by normalised convolution
    shifts = np.array([f["comet_shift_full"] for f in geo["frames"] if f["name"] not in excl_sky], float)
    trail = float(np.ptp(shifts, axis=0).max()) if len(shifts) else 0.0
    Lg = S[..., 1]; hp = Lg - cv2.GaussianBlur(Lg, (0, 0), 6); hn = mad(hp[::7, ::7].ravel())
    r1 = int(trail / 2 + 6); r2 = int(trail / 2 + 22)
    m1 = cv2.dilate((hp > 5 * hn).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1)))
    m2 = cv2.dilate((hp > 80 * hn).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1)))
    r3 = int(trail / 2 + 60)
    m3 = cv2.dilate((hp > 600 * hn).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r3 + 1, 2 * r3 + 1)))
    # stars out of the comet stack by subtraction, not by masking: the stars of the star stack (small-scale part
    # only), moved along the comet track and averaged, are exactly the star trails of the comet stack. This keeps
    # the structure of the tail. Only very bright stars (residue of saturation) are still masked and filled.
    def shift_img(img, dx, dy):
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    starm = cv2.dilate((hp > 3 * hn).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    Sst = (S - cv2.GaussianBlur(S, (0, 0), 6)) * starm[..., None]
    qs = shifts[np.linspace(0, len(shifts) - 1, min(24, len(shifts))).astype(int)] if len(shifts) else np.zeros((1, 2))
    best = None
    for sgn in (-1.0, 1.0):
        Tr = np.zeros_like(S)
        for dx, dy in qs:
            Tr += shift_img(Sst, sgn * dx, sgn * dy)
        Tr /= len(qs)
        test = C - Tr; e = float(np.abs(test[..., 1] - cv2.GaussianBlur(test[..., 1], (0, 0), 6))[::3, ::3].mean())
        print(f"  star-trail subtraction, sign {sgn:+.0f}: small-scale residual {e:.6f}")
        if best is None or e < best[0]: best = (e, test)
    Cs = best[1]; del best, Tr, test
    smask = (m3 > 0) & (rhead > 25)
    keep = (~smask).astype(np.float32)
    for sig in (6, 16, 40):                                                 # fill holes, wider passes for the big ones
        num = cv2.GaussianBlur(Cs * keep[..., None], (0, 0), sig); den = cv2.GaussianBlur(keep, (0, 0), sig)
        fill = num / np.maximum(den, 1e-6)[..., None]
        hole = smask & (den > 0.02)
        Cs[hole] = fill[hole]; keep = np.maximum(keep, (den > 0.02).astype(np.float32)); smask = smask & ~(den > 0.02)
    print(f"stars subtracted from the comet stack (trail {trail:.1f} px, {len(qs)} track samples); bright stars masked r {r3} px")


    # ---- comet layer: the checked clean comet layer (comet_layer_check.py), back to sensor orientation
    cl = np.nan_to_num(tifffile.imread(os.path.join(a.comet_layer, "彗星图层_线性_32bit.tif")).astype(np.float32))
    Cl = np.zeros_like(S); Cl[140:H - 140, 140:W - 140] = np.rot90(cl, -1)
    Cl = Cl * skysoft[..., None]
    # faint parts smoothed: the faint tail has no structure below ~10 px, its noise only shows as coloured grain once
    # stretched. Weight from the smoothed brightness relative to the sky noise; the bright inner tail stays sharp.
    Lcl = cv2.GaussianBlur(lum(Cl), (0, 0), 8)
    nsm = mad(lum(S)[::7, ::7][sky[::7, ::7] > 0.99] - cv2.GaussianBlur(lum(S), (0, 0), 8)[::7, ::7][sky[::7, ::7] > 0.99])
    wsh = np.clip((Lcl / max(nsm, 1e-9) - 3) / 12, 0, 1)[..., None]
    Clb = cv2.GaussianBlur(Cl, (0, 0), 5)
    Cl = (Clb + (Cl - Clb) * wsh).astype(np.float32)
    print(f"comet layer: faint parts smoothed (sigma 5 px) below ~15 x the sky noise {nsm:.5f}")
    # sky without the comet: the comet as it is smeared in the star stack (it moved during the run) subtracted.
    # Faint comet light that is not in the comet layer (cut by its black background) simply stays in the sky layer.
    q = shifts[np.linspace(0, len(shifts) - 1, min(12, len(shifts))).astype(int)] if len(shifts) else np.zeros((1, 2))
    # the sign of the track relative to the star stack is tested, not assumed: the right one leaves no dark crescent
    # and no ghost head round the nucleus (least small-scale residual within 150 px of the head)
    near = (rhead < 150)
    best = None
    for sgn in (1.0, -1.0):
        Csm = np.zeros_like(Cl)
        for dx, dy in q:
            Csm += cv2.warpAffine(Cl, np.float32([[1, 0, sgn * dx], [0, 1, sgn * dy]]), (W, H), flags=cv2.INTER_LINEAR)
        Csm /= len(q)
        t_ = lum(S - Csm); e_ = float(np.abs(t_ - cv2.GaussianBlur(t_, (0, 0), 20))[near].mean())
        print(f"  comet smear sign {sgn:+.0f}: residual round the head {e_:.6f}")
        if best is None or e_ < best[0]: best = (e_, Csm)
    Csm = best[1]; del best
    Snc = (S - Csm).astype(np.float32)
    # nucleus: the smeared nucleus lands a few px off in the star stack; inside 40 px the sky layer is the sky
    # round the head (60..150 px, median), blended back by 70 px. The comet layer keeps the nucleus as stacked.
    nann = (rhead > 60) & (rhead < 150) & (sky > 0.5)
    if nann.sum() > 100:
        sl_ = np.median(Snc[nann], axis=0).astype(np.float32)
        wq_ = np.clip((25 - rhead) / 10, 0, 1).astype(np.float32)[..., None]
        # sky grain for the filled disc: the small-scale part of the sky 300 px to the side (across the tail), so the
        # disc has the same noise as its surroundings (invented texture, a few dozen px; reported)
        adn = np.array(a.anti, float); adn /= np.linalg.norm(adn); ox, oy = int(round(-300 * adn[1])), int(round(300 * adn[0]))
        y0n, y1n, x0n, x1n = int(cy) - 40, int(cy) + 41, int(cx) - 40, int(cx) + 41
        src_ = Snc[y0n + oy:y1n + oy, x0n + ox:x1n + ox]
        tex = src_ - cv2.GaussianBlur(src_, (0, 0), 6)
        fillv = np.broadcast_to(sl_, Snc.shape).copy()
        fillv[y0n:y1n, x0n:x1n] += tex
        Snc = (wq_ * fillv + (1 - wq_) * Snc).astype(np.float32); del fillv
        print(f"  nucleus: sky layer inside 25 px from the sky round the head, grain copied from ({ox:+d}, {oy:+d}) px (invented texture)")
    print(f"comet layer loaded from {a.comet_layer}; sky = star stack minus the comet smeared along its track")
    if a.flatten_starless > 0:
        # starless large-scale flattening of the sky layer: stars out by medians at 1/8 scale, comet region (its layer,
        # dilated, plus a wedge along the tail) and the horizon band left out, holes filled by normalised Gaussian
        # smoothing (sigma a.flatten_starless), the result minus its median subtracted from the sky only
        q = 8; h8, w8 = H // q, W // q
        Sq = cv2.resize(Snc, (w8, h8), interpolation=cv2.INTER_AREA)
        for _ in range(3): Sq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Sq[..., c]), 5) for c in range(3)])
        skq = cv2.resize(sky, (w8, h8)) > 0.99
        cmq = cv2.resize(lum(Cl), (w8, h8), interpolation=cv2.INTER_AREA) > 0.0002
        cmq = cv2.dilate(cmq.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        yq, xq = np.mgrid[0:h8, 0:w8].astype(np.float32); xq = (xq + .5) * q; yq = (yq + .5) * q
        adn = -np.array(a.anti, float); adn /= np.linalg.norm(adn)                 # tail side, roughly
        rr_ = np.hypot(xq - cx, yq - cy); cc_ = ((xq - cx) * adn[0] + (yq - cy) * adn[1]) / np.maximum(rr_, 1)
        wedge = (cc_ > np.cos(np.radians(16))) | (rr_ < 500)
        # horizon band: sky within 40 binned px (320 px) of the ground
        gq = cv2.dilate((~skq).astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
        okf = (skq & ~cmq & ~wedge & ~gq).astype(np.float32)
        sg = a.flatten_starless / q; LSf = np.zeros_like(Sq)
        for c in range(3):
            LSf[..., c] = cv2.GaussianBlur(Sq[..., c] * okf, (0, 0), sg) / np.maximum(cv2.GaussianBlur(okf, (0, 0), sg), 1e-3)
        LSf -= np.median(LSf[okf > 0], 0)
        tap = cv2.GaussianBlur(skq.astype(np.float32) * (1 - gq), (0, 0), 10)        # fade out toward the ground
        LSf *= tap[..., None]
        print(f"starless flattening (sigma {a.flatten_starless:.0f} px): removed G range {1e3 * np.percentile(LSf[..., 1][okf > 0], 1):.3f}..{1e3 * np.percentile(LSf[..., 1][okf > 0], 99):.3f} e-3; "
              f"{100 * (1 - okf[skq].mean()):.0f}% of the sky filled from around (comet, horizon)")
        Snc = (Snc - cv2.resize(LSf, (W, H), interpolation=cv2.INTER_CUBIC) * skysoft[..., None]).astype(np.float32)


    # ---- dust / ion split by colour
    sm = np.dstack([cv2.GaussianBlur(Cl[..., c], (0, 0), 8) for c in range(3)])
    ring = (rhead > 60) & (rhead < 220) & (sky > 0.5)
    d = (sm[ring] * lum(sm)[ring][:, None]).sum(0); d /= d.sum()
    i = np.array(a.ion_rgb, np.float64); i /= i.sum()
    A = np.stack([d, i], 1); pinv = np.linalg.pinv(A)
    coef = sm.reshape(-1, 3) @ pinv.T; ad = coef[:, 0]; ai = coef[:, 1]
    neg = ai < 0; ad[neg] = (sm.reshape(-1, 3)[neg] @ d) / (d @ d); ai[neg] = 0
    neg = ad < 0; ai[neg] = (sm.reshape(-1, 3)[neg] @ i) / (i @ i); ad[neg] = 0
    f_ion = (np.clip(ai, 0, None) / np.maximum(np.clip(ad, 0, None) + np.clip(ai, 0, None), 1e-12)).reshape(H, W).astype(np.float32)
    f_ion = np.where(rhead < 40, 0, f_ion)
    ion = Cl * cv2.GaussianBlur(f_ion, (0, 0), 8)[..., None]; dust = Cl - ion     # ion fraction smoothed: no colour noise, no dark pits
    tot = float(lum(Cl)[sky > 0.5].sum()); print(f"dust colour R:G:B {d[0] / d[1]:.2f}:1:{d[2] / d[1]:.2f}; "
                                                 f"ion colour {i[0] / i[1]:.2f}:1:{i[2] / i[1]:.2f}; ion share of the comet light {100 * float(lum(ion)[sky > 0.5].sum()) / max(tot, 1e-12):.1f}%")

    # ---- ground: ground-aligned stack on a canvas, cut out with the reference sky mask (draft cut, refine in Photoshop)
    gpath = a.ground_file or os.path.join(wd, f"{a.tag}_ground_p_linear32.tif")
    G = np.zeros_like(S); galpha = np.zeros((H, W), np.float32)
    if os.path.exists(gpath):
        g = np.nan_to_num(tifffile.imread(gpath).astype(np.float32)); gw = g.shape[1]
        b0 = float(np.median(bg[..., 1][sky > 0.5]))
        G[:, :gw] = g - np.float32(b0)
        # horizon per row from the reference sky mask, the tree bump removed by an opening of the profile
        first = np.where(skyh.any(1), skyh.argmax(1), skyh.shape[1]).astype(np.float32)
        hz = cv2.dilate(cv2.erode(first.reshape(-1, 1), np.ones((801, 1))), np.ones((801, 1))).ravel() * 2   # full px
        hz = cv2.resize(hz.reshape(-1, 1), (1, H), interpolation=cv2.INTER_LINEAR).ravel()
        below = (xx < (hz[:, None] - 150)).astype(np.float32)          # safely under the ridge; the darkness test does the rest
        # tree and ridge against the sky: each pixel a mix of a dark foreground (about 0.45 of the sky there) and
        # the sky (bg). alpha from the brightness ratio; the foreground colour unmixed, so no pale sky rim remains.
        Bs = bg[:, :gw]
        ratio = lum(g) / np.maximum(lum(Bs), 1e-6)
        band = (xx[:, :gw] < hz[:, None] + 1800).astype(np.float32)
        at = np.clip((0.95 - cv2.GaussianBlur(ratio, (0, 0), 0.7)) / 0.40, 0, 1) * band
        at = np.where(at < 0.15, 0, at).astype(np.float32)
        Fg = (g - (1 - at)[..., None] * Bs) / np.maximum(at, 0.5)[..., None]
        g = np.where(((at > 0) & (below[:, :gw] < 1))[..., None], np.clip(Fg, 0, None), g).astype(np.float32)
        G[:, :gw] = g - np.float32(b0)
        al = np.maximum(below[:, :gw], at)
        galpha[:, :gw] = cv2.GaussianBlur(al, (0, 0), 1.5)
        # tree smear: the tree moves against the stars in a tracked sequence and leaves a dark shadow in the
        # star-aligned stacks next to it. Found as sky clearly darker than its surroundings near the horizon;
        # filled from the sky around it (smooth: no stars there). Reported as filled data.
        # expected sky from the sky around (dark parts left out, two passes), compared at 1/8 scale
        Lq = cv2.medianBlur(np.ascontiguousarray(cv2.resize(lum(S), (W // q8, H // q8), interpolation=cv2.INTER_AREA)), 5)
        w0 = (cv2.resize(sky, (W // q8, H // q8)) > 0.99).astype(np.float32)
        nc = lambda v, w: cv2.GaussianBlur(v * w, (0, 0), 15) / np.maximum(cv2.GaussianBlur(w, (0, 0), 15), 1e-3)
        E = nc(Lq, w0); w1 = w0 * (Lq > E - 0.02 * lvl); E = nc(Lq, w1)
        gq = ((Lq < E - 0.02 * lvl) & (cv2.resize(galpha, (W // q8, H // q8)) < 0.5)).astype(np.uint8)
        ghost = (cv2.resize(gq, (W, H), interpolation=cv2.INTER_NEAREST) > 0) & (xx < hz[:, None] + 1800) & (galpha < 0.5)
        ghost = cv2.dilate(ghost.astype(np.uint8), np.ones((61, 61), np.uint8))
        gz = cv2.GaussianBlur(ghost.astype(np.float32), (0, 0), 20)              # wide blend: no visible seam
        if ghost.sum() > 0:
            wfill = ((sky > 0.99) & (ghost == 0)).astype(np.float32); den = cv2.GaussianBlur(wfill, (0, 0), 40)
            ys, xs_ = np.where(ghost > 0); span = int(xs_.max() - xs_.min()) + 200
            src = np.roll(Snc, -span, axis=1)                                 # sky texture from 'span' px farther from the horizon
            srcl = cv2.GaussianBlur(src, (0, 0), 40)
            for c in range(3):
                fil = cv2.GaussianBlur(Snc[..., c] * wfill, (0, 0), 40) / np.maximum(den, 1e-3)
                Snc[..., c] = Snc[..., c] * (1 - gz) + (fil + src[..., c] - srcl[..., c]) * gz
            print(f"  tree smear: sky texture cloned from {span} px farther up, level matched")
            Cl = Cl * (1 - gz)[..., None]; dust = dust * (1 - gz)[..., None]; ion = ion * (1 - gz)[..., None]
        print(f"tree smear filled from the surrounding sky: {int(ghost.sum())} px ({100 * ghost.sum() / ghost.size:.2f} % of the frame)")
        if a.tree_glow_fill:
            # the tree (it moves against the stars) and its smear sit in the horizon glow; a fill from farther up has
            # no glow. Here the smooth sky (stars out) round the tree is replaced, per height above the ridge (hz,
            # tree bump removed), by a sideways interpolation between the sky just left and right of the tree zone.
            # The small-scale part (stars, grain) stays. Filled data, reported.
            topx = np.where((galpha > 0.5).any(1), (W - 1) - np.argmax((galpha > 0.5)[:, ::-1], axis=1), 0).astype(np.float32)
            tall = (topx > hz + 250)                                            # rows where the foreground rises above the ridge: the tree
            gh_rows = ((ghost > 0) & (xx < hz[:, None] + 1500)).any(1)
            zr = np.where(tall | gh_rows)[0]
            if len(zr):
                mg = 900                                                        # the tree sweeps ~800 px sideways over the run (50 mm)
                ya, yb = int(zr.min()) - mg, int(zr.max()) + mg; ya = max(ya, 400); yb = min(yb, H - 400)
                Hh = 2200                                                       # heights above the ridge handled
                lowS = cv2.resize(Snc, (W // q8, H // q8), interpolation=cv2.INTER_AREA)
                for _ in range(3): lowS = np.dstack([cv2.medianBlur(np.ascontiguousarray(lowS[..., c]), 5) for c in range(3)])
                lowS = cv2.resize(lowS, (W, H), interpolation=cv2.INTER_LINEAR)
                hs = np.arange(0, Hh, 8)
                def prof(r0, r1):
                    rows = np.arange(max(r0, 0), min(r1, H), 8); P_ = []
                    for r in rows:
                        xs_r = np.clip(hz[r] + hs, 0, W - 1).astype(int); v = lowS[r, xs_r].copy()
                        v[sky[r, xs_r] < 0.99] = np.nan; P_.append(v)
                    return np.nanmedian(np.array(P_), axis=0)
                pl = prof(ya - 400, ya); pr_ = prof(yb, yb + 400)
                for arr in (pl, pr_):                                           # holes (no sky at that height): from the other side / above
                    for c in range(3):
                        bad = ~np.isfinite(arr[:, c])
                        if bad.any() and (~bad).any(): arr[bad, c] = np.interp(np.where(bad)[0], np.where(~bad)[0], arr[~bad, c])
                pl = np.where(np.isfinite(pl), pl, pr_); pr_ = np.where(np.isfinite(pr_), pr_, pl)
                Snew = Snc.copy(); wz = np.zeros((H, W), np.float32)
                for r in range(ya, yb):
                    f_ = (r - ya) / max(yb - ya, 1); target = (1 - f_) * pl + f_ * pr_       # (len(hs), 3)
                    x0 = int(max(hz[r], 0)); x1 = int(min(hz[r] + Hh, W))
                    if x1 <= x0: continue
                    hh_ = np.arange(x0, x1) - hz[r]
                    tg = np.stack([np.interp(hh_, hs, target[:, c]) for c in range(3)], 1)
                    Snew[r, x0:x1] = Snc[r, x0:x1] - lowS[r, x0:x1] + tg
                    ew = np.clip(np.minimum(r - ya, yb - r) / 300.0, 0, 1)
                    hw = np.clip((Hh - hh_) / 500.0, 0, 1)
                    wz[r, x0:x1] = ew * hw
                wz = cv2.GaussianBlur(wz, (0, 0), 15) * sky
                Snc = (Snc * (1 - wz[..., None]) + Snew * wz[..., None]).astype(np.float32)
                print(f"  tree glow fill: rows {ya}..{yb}, up to {Hh} px above the ridge, sky glow interpolated sideways at equal height "
                      f"({100 * float((wz > 0.01).mean()):.2f} % of the frame, filled data)")
    else:
        print("no ground stack: ground layer left empty")

    # ---- camera picture of the reference frame (embedded JPG), sensor orientation: colour reference
    import rawpy
    refp = next(f["path"] for f in geo["frames"] if f["name"] == a.ref)
    with rawpy.imread(refp) as rw:
        cam = cv2.imdecode(np.frombuffer(rw.extract_thumb().data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    if (cam.shape[0] > cam.shape[1]) != (H > W):                           # Sony stores the preview upright: back to sensor orientation
        cam = np.ascontiguousarray(np.rot90(cam, -1))
    cam = cv2.resize(cam, (W, H), interpolation=cv2.INTER_AREA)
    dec = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    hi_sky = (sky > 0.99) & (rr > 0.0)
    cam_lin = np.median(dec(cam[hi_sky]), 0); bg_lin = np.median(bg[hi_sky], 0)
    cfac = (cam_lin / cam_lin[1]) / (bg_lin / bg_lin[1])                    # make the glow the camera's sky colour
    bgn = (bg - np.median(bg[..., 1][sky > 0.99]) * 0.0) * cfac.astype(np.float32)
    print(f"sky glow colour from the camera picture: R/G {cam_lin[0] / cam_lin[1]:.2f} B/G {cam_lin[2] / cam_lin[1]:.2f} (stack glow was {bg_lin[0] / bg_lin[1]:.2f} / {bg_lin[2] / bg_lin[1]:.2f})")

    # ---- dust shadow leftovers (out-of-focus dust is ring-shaped; the model division leaves rings): inside each
    # spot the low-frequency part of the sky layer is replaced by the surroundings interpolated inwards; the stars
    # (small scale) stay as they are
    ke9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for dx_, dy_, dr_ in a.dust_spot:
        Rr = int(2.2 * dr_); x0, x1 = int(max(dx_ - 3 * Rr, 0)), int(min(dx_ + 3 * Rr, W)); y0, y1 = int(max(dy_ - 3 * Rr, 0)), int(min(dy_ + 3 * Rr, H))
        win = Snc[y0:y1, x0:x1]
        low = cv2.GaussianBlur(cv2.dilate(cv2.erode(win, ke9), ke9), (0, 0), 12)
        yw, xw = np.mgrid[y0:y1, x0:x1]; dd = np.hypot(xw - dx_, yw - dy_)
        out_ = ((dd > Rr) & (dd < 2 * Rr)).astype(np.float32); sg = Rr / 2
        fil = np.dstack([cv2.GaussianBlur(low[..., c] * out_, (0, 0), sg) / np.maximum(cv2.GaussianBlur(out_, (0, 0), sg), 1e-4) for c in range(3)])
        fe = (0.5 + 0.5 * np.cos(np.pi * np.clip((dd - 0.6 * Rr) / (0.4 * Rr), 0, 1)))[..., None]   # soft edge
        Snc[y0:y1, x0:x1] = (win + (fil - low) * fe).astype(np.float32)
        print(f"  dust ring at ({dx_:.0f}, {dy_:.0f}): low-frequency sky inside r {Rr} replaced by the surroundings (stars kept)")


    # ---- one stretch for everything (display-referred)
    top = float(np.percentile(C[..., 1][rhead < 8], 99)) * 1.1
    def f(x):
        y = np.arcsinh((x + (1 - a.sky_black) * n) / (a.k * n)) / np.arcsinh((top + (1 - a.sky_black) * n) / (a.k * n))
        return np.clip(y, 0, 1).astype(np.float32)
    M8 = 140                                                                  # edge strips of partial coverage cut off
    up = lambda x: np.ascontiguousarray(np.rot90(x[M8:-M8, M8:-M8], 1))                    # sensor -> upright (camera in portrait)
    L_sky = f(Snc); L_sd = f(Snc + dust); L_sdi = f(Snc + dust + ion)
    if a.star_reduce > 0:                                                     # fainter stars: the comet stands out (taste: variants)
        ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        bgs = cv2.dilate(cv2.erode(L_sky, ke), ke); red = np.clip(L_sky - bgs, 0, None) * np.clip(np.float32(a.star_reduce) + 0.5 * np.clip((rr - 0.7) / 0.3, 0, 1), 0, 0.85).astype(np.float32)[..., None]
        L_sky = L_sky - red; L_sd = np.maximum(L_sd - red, 0); L_sdi = np.maximum(L_sdi - red, 0); del bgs, red
    L_dust = L_sd - L_sky; L_ion = L_sdi - L_sd; L_comet = L_sdi - L_sky
    if a.sky_override:
        # sky layer replaced by an edited one (upright, decoded); comet layers stay the differences computed above
        so = tifffile.imread(a.sky_override).astype(np.float32)[..., :3]
        enc_ = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
        L_sky = L_sky.copy(); L_sky[140:H - 140, 140:W - 140] = np.rot90(enc_(so), -1)
        print(f"sky layer replaced by {a.sky_override} (filled data there; reported)")
    L_boost = np.clip(f(Snc + a.comet_gain * Cl) - f(Snc + dust + ion), 0, None)            # turn on to make the comet brighter
    base = Snc + a.comet_gain * Cl
    # ---- sky like the camera picture: the large-scale difference (camera JPG minus our star layer), measured
    # with stars median-filtered out and the comet left out (where our comet layer is visible), smoothed over ~400 px,
    # added as a light layer. Our stars and comet sit on top; the sky brightness and colour are the camera's.
    def small(img): 
        q = cv2.resize(img, (W // q8, H // q8), interpolation=cv2.INTER_AREA)
        return np.dstack([cv2.medianBlur(np.ascontiguousarray(q[..., c]), 5) for c in range(3)])
    # comet left out generously: the camera picture shows the comet wider than our layer (faint wings, coma)
    cmq = cv2.resize((L_comet.max(2) > 0.01).astype(np.uint8) * 255, (W // q8, H // q8), interpolation=cv2.INTER_AREA) > 0
    cmq = cv2.dilate(cmq.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    okg = ((cv2.resize(sky, (W // q8, H // q8)) > 0.99) & ~cmq).astype(np.float32)
    okg = cv2.erode(okg, np.ones((5, 5), np.uint8))
    dq = small(cam) - small(L_sky)
    # smooth surface (2-D polynomial, degree 4, robust): the camera picture has dust shadows; a blur would keep them
    hq, wq = dq.shape[:2]; yv, xv = np.mgrid[0:hq, 0:wq]; xn = (xv / wq * 2 - 1).ravel(); yn = (yv / hq * 2 - 1).ravel()
    # the moonlit sky as a function of height above the horizon only (sensor x), the same across the frame:
    # the camera picture is vignetted and has a light dome; a 2-D fit would put round structures into the sky
    A = np.stack([xn ** i * yn ** j for i in range(5) for j in range(1)], 1).astype(np.float64)
    use = okg.ravel() > 0.5
    Gq = np.zeros_like(dq)
    for c in range(3):
        v = dq[..., c].ravel().astype(np.float64); m = use.copy()
        for _ in range(4):
            co, *_ = np.linalg.lstsq(A[m], v[m], rcond=None); rr_ = v - A @ co
            sd = 1.4826 * np.median(np.abs(rr_[m])); m = use & (np.abs(rr_) < 2.5 * sd)
        Gq[..., c] = (A @ co).reshape(hq, wq).astype(np.float32)
    # colour of the moonlit sky: only a gentle (degree-2) change across the frame; brightness keeps degree 4
    Lg = np.maximum(Gq.mean(2), 1e-4); A2 = A[:, [k for k, (i, j) in enumerate([(i, j) for i in range(5) for j in range(1)]) if i <= 2]]
    for c in range(3):
        v = (Gq[..., c] / Lg).ravel().astype(np.float64); co, *_ = np.linalg.lstsq(A2[use], v[use], rcond=None)
        Gq[..., c] = (Lg * (A2 @ co).reshape(hq, wq)).astype(np.float32)
    L_glow = np.clip(cv2.resize(Gq, (W, H), interpolation=cv2.INTER_CUBIC), 0, None)          # everywhere: the ground layer covers it below
    print("camera-matched sky light added (median, display units):", np.round(np.median(L_glow[sky > 0.99], 0), 3))
    GLOW = a.glow                                                               # dark night sky by default; layer is in the PSD, hidden
    # ground: own black point, then per channel matched to the camera picture (median and 90th percentile)
    gm = galpha > 0.99
    if gm.sum() > 1000:
        gb = np.percentile(G[gm].mean(1), 1)
        L_gnd = f(G - np.float32(gb))
        for c in range(3):
            o50, o90 = np.percentile(L_gnd[..., c][gm], [50, 90]); c50, c90 = np.percentile(cam[..., c][gm], [50, 90])
            L_gnd[..., c] = np.clip(L_gnd[..., c] * (a.ground_level * c50 / max(o50, 1e-6)), 0, 1)   # gain only: keeps our tonal shape
        print("ground matched to the camera picture: median", np.round(np.median(L_gnd[gm], 0), 3), "camera", np.round(np.median(cam[gm], 0), 3))
    else:
        L_gnd = f(G)
    comp = galpha[..., None] * L_gnd + (1 - galpha[..., None]) * np.clip(L_sky + L_dust + L_ion + GLOW * L_glow, 0, 1)   # comet as stacked (the 35mm v3 look); boost layer off
    comp0 = galpha[..., None] * L_gnd + (1 - galpha[..., None]) * np.clip(L_sky + L_dust + L_ion + L_glow, 0, 1)
    err = float(np.abs(np.clip(L_sky + L_dust + L_ion, 0, 1) - L_sdi).max())
    print(f"recombination sky + dust + ion vs stretched sum: max |diff| {err:.2e}")
    L = {k: up(v) for k, v in dict(sky=L_sky, dust=L_dust, ion=L_ion, comet=L_comet, glow=L_glow, gnd=L_gnd, comp=comp, comp0=comp0, boost=L_boost).items()}
    alpha = up(galpha); Hu, Wu = alpha.shape
    if a.ground_rgba:
        gr = tifffile.imread(a.ground_rgba).astype(np.float32) / 65535
        assert gr.shape[:2] == alpha.shape, (gr.shape, alpha.shape)
        L["gnd"] = np.ascontiguousarray(gr[..., :3]); alpha = np.ascontiguousarray(gr[..., 3])
        L["comp"] = alpha[..., None] * L["gnd"] + (1 - alpha[..., None]) * np.clip(L["sky"] + L["dust"] + L["ion"] + GLOW * L["glow"], 0, 1)
        print("ground layer and cut-out replaced by", a.ground_rgba)
    u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
    names = [("图层1_星空_无彗星", "sky"), ("图层2_彗星_尘埃尾_黑底_线性减淡", "dust"), ("图层3_彗星_离子尾_颜色分解_黑底_线性减淡", "ion"),
             ("备用_彗星完整_黑底_线性减淡", "comet"), ("图层6_天光_取自相机原图_黑底_线性减淡", "glow")]
    for nm, k in names:
        tifffile.imwrite(P(nm + "_16bit.tif"), u16(L[k]), photometric="rgb", compression="zlib")
    w32(P("图层1_星空_无彗星_32bit.tif"), L["sky"])
    w32_add(P("图层2_彗星_尘埃尾_黑底_线性减淡_32bit.tif"), L["sky"], L["dust"])
    w32_add(P("图层3_彗星_离子尾_颜色分解_黑底_线性减淡_32bit.tif"), np.clip(L["sky"] + L["dust"], 0, 1), L["ion"])
    tifffile.imwrite(P("图层4_地景_初步抠图_透明底_16bit.tif"), np.dstack([u16(L["gnd"]), u16(alpha)]), photometric="rgb",
                     extrasamples=["unassalpha"], compression="zlib")
    tifffile.imwrite(P("图层4b_地景_未抠图_自己抠用_16bit.tif"), u16(L["gnd"]), photometric="rgb", compression="zlib")   # full frame, for a hand-made cut-out
    tifffile.imwrite(P("最终合成_16bit.tif"), u16(L["comp"]), photometric="rgb", compression="zlib"); w32(P("最终合成_32bit.tif"), L["comp"])
    tifffile.imwrite(P(f"图层5_彗星加亮x{a.comet_gain:g}_黑底_线性减淡_16bit.tif"), u16(L["boost"]), photometric="rgb", compression="zlib")
    cb = alpha[..., None] * L["gnd"] + (1 - alpha[..., None]) * np.clip(L["sky"] + L["dust"] + L["ion"] + L["boost"], 0, 1)
    cv2.imwrite(P(f"变体_彗星加亮x{a.comet_gain:g}.jpg"), (cb * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]); del cb
    cg = alpha[..., None] * np.clip(L["gnd"] / a.ground_level, 0, 1) + (1 - alpha[..., None]) * np.clip(L["sky"] + L["dust"] + L["ion"] + L["boost"] + L["glow"], 0, 1)
    cv2.imwrite(P("变体_像相机原图_月光亮天空.jpg"), (cg * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]); del cg
    cv2.imwrite(P(f"最终合成.jpg"), (L["comp"] * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    for nm, k in (("预览_彗星完整_黑底.jpg", "comet"), ("预览_尘埃尾.jpg", "dust"), ("预览_离子尾_颜色分解.jpg", "ion")):
        v = L[k] / max(float(np.percentile(L[k], 99.99)), 1e-6)
        cv2.imwrite(P(nm), (np.clip(v, 0, 1) * 255).astype(np.uint8)[::2, ::2, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    from pytoshop.user import nested_layers as nl
    from pytoshop import enums, image_data
    def layer(name, rgb, al=None, visible=True, mode=enums.BlendMode.normal, op=255):
        ch = {c: u16(rgb[..., c]) for c in range(3)}; ch[-1] = u16(al) if al is not None else np.full((Hu, Wu), 65535, np.uint16)
        return nl.Image(name=name, visible=visible, opacity=op, blend_mode=mode, top=0, left=0, bottom=Hu, right=Wu, channels=ch)
    LD = enums.BlendMode.linear_dodge
    layers = [layer("地景_初步抠图(透明底)", L["gnd"], alpha), layer("地景_完整未抠(备用)", L["gnd"], None, False),
              layer(f"天光_取自相机原图(线性减淡,不透明度{round(100 * a.glow)}%=月光天空的{round(100 * a.glow)}%)", L["glow"], None, a.glow > 0, LD, int(round(255 * max(a.glow, 0.01)))),
              layer("彗星完整_黑底(备用,线性减淡)", L["comet"], None, False, LD),
              layer(f"彗星加亮x{a.comet_gain:g}(线性减淡,默认关;打开或调不透明度=更亮)", L["boost"], None, False, LD),
              layer("彗星_离子尾_颜色分解(线性减淡)", L["ion"], None, True, LD),
              layer("彗星_尘埃尾(线性减淡)", L["dust"], None, True, LD),
              layer("星空_无彗星", L["sky"])]
    psd = nl.nested_layers_to_psd(layers, color_mode=enums.ColorMode.rgb, depth=enums.ColorDepth.depth16, size=(Wu, Hu),
                                  compression=enums.Compression.raw)
    psd.image_data = image_data.ImageData(channels=np.ascontiguousarray(u16(L["comp"]).transpose(2, 0, 1)), compression=enums.Compression.raw)
    with open(P("最终合成_分层.psd"), "wb") as fd:
        psd.write(fd)
    json.dump(dict(title=a.title, ring_profile_G_before=ring_report[1], noise=n, top=top, k=a.k, trail_px=trail, dust_rgb=d.tolist(), ion_rgb=i.tolist(),
                   recombination_maxdiff=err), open(P("参数.json"), "w"), indent=1, ensure_ascii=False)
    print("written", a.out)


if __name__ == "__main__":
    main()
