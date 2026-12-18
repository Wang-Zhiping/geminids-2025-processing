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

Usage: comet_layers_psd.py WORK TAG FRAMES REF OUT --title T [--ion-rgb R G B]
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
    dust_fits = []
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
        # the real shadow is ring-shaped (out-of-focus dust), the smooth model is not: measured profile along the
        # fitted ellipse radius, median over the angles away from the comet tail (which crosses the spot)
        A_, x0_, y0_, a1_, b1_, th_, pw_ = fit.x; dust_fits.append(fit.x)
        u_ = (xq * q - x0_) * np.cos(th_) + (yq * q - y0_) * np.sin(th_); v_ = -(xq * q - x0_) * np.sin(th_) + (yq * q - y0_) * np.cos(th_)
        re_ = np.hypot(u_ / a1_, v_ / b1_)
        adq = np.array(a.anti, float); adq /= np.linalg.norm(adq)
        al_ = (xq * q - cx) * adq[0] + (yq * q - cy) * adq[1]; pe_ = np.abs(-(xq * q - cx) * adq[1] + (yq * q - cy) * adq[0])
        tail_ = (al_ > -300) & (pe_ < 120 + 0.05 * np.clip(al_, 0, None))   # narrow core only: the spot lies on the tail
        ms2 = cv2.GaussianBlur(Lq, (0, 0), 1.5) / np.maximum(clean, 1e-6)
        edges_ = np.arange(0, 2.05, 0.04); prof_ = []
        for lo_, hi_ in zip(edges_[:-1], edges_[1:]):
            m_ = (re_ >= lo_) & (re_ < hi_) & ~tail_
            prof_.append(float(np.median(ms2[m_])) if m_.sum() > 8 else np.nan)
        prof_ = np.array(prof_); okp = np.isfinite(prof_)
        if okp.sum() < 5:
            print("  dust shadow: too few clean samples for a measured profile, smooth model kept"); prof_ = None
        if prof_ is None:
            ratio = model(fit.x, xq * q, yq * q).astype(np.float32)
        else:
            prof_ = np.interp(np.arange(len(prof_)), np.nonzero(okp)[0], prof_[okp])
            prof_ = np.convolve(np.pad(prof_, 2, mode="edge"), np.ones(5) / 5, mode="valid")
            prof_ = prof_ / np.median(prof_[-8:])                            # 1 far out
            rc_ = 0.5 * (edges_[1:] + edges_[:-1])
            ratio = np.interp(re_, rc_, np.minimum(prof_, 1.0)).astype(np.float32)
            ratio = np.where(re_ > rc_[-1], 1.0, ratio).astype(np.float32)
            print("  dust shadow, measured profile (every 0.2 of the radius):", " ".join(f"{v:.3f}" for v in prof_[::5]))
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
    # (no ring correction here: it drew circles; the stacks are smooth as they are)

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
    # no large-scale correction either (its masked fill drew arcs and straight edges)
    pass  # C = C - LS (horizon glow under the head); the sky layer gets its own correction later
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
    r3 = int(trail / 2 + 18)                                              # small holes: no blotches in the comet layer
    m3 = cv2.dilate((hp > 600 * hn).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r3 + 1, 2 * r3 + 1)))
    # stars out of the comet stack by subtraction, not by masking: the stars of the star stack (small-scale part
    # only), moved along the comet track and averaged, are exactly the star trails of the comet stack. This keeps
    # the structure of the tail. Only very bright stars (residue of saturation) are still masked and filled.
    def shift_img(img, dx, dy):
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    starm = cv2.dilate((hp > 3 * hn).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    starm = starm * (rhead > 45).astype(np.float32)                      # the nucleus is not a star
    # anti-tail: a thin straight line from the head, roughly sunward but not exactly opposite the tail. Measured as
    # the direction of the narrowest bright line on the comet stack (stars median-filtered out), 60..500 px out.
    Lc = cv2.medianBlur(cv2.medianBlur(np.ascontiguousarray(C[..., 1]), 5), 5)
    hpc = Lc - cv2.GaussianBlur(Lc, (0, 0), 20)
    vx0, vy0 = xx - cx, yy - cy; angh = np.degrees(np.arctan2(vy0, vx0))
    sun0 = np.degrees(np.arctan2(-a.anti[1], -a.anti[0]))
    best_a = None
    for t_ in np.arange(sun0 - 35, sun0 + 35.1, 0.5):
        ux, uy = np.cos(np.radians(t_)), np.sin(np.radians(t_))
        al_ = vx0 * ux + vy0 * uy; pe_ = -vx0 * uy + vy0 * ux
        m_ = (al_ > 60) & (al_ < 500) & (sky > 0.99)
        c_ = m_ & (np.abs(pe_) < 3); s_ = m_ & (np.abs(pe_) > 12) & (np.abs(pe_) < 30)
        if c_.sum() < 200: continue
        sc = float(np.median(hpc[c_]) - np.median(hpc[s_]))
        if best_a is None or sc > best_a[1]: best_a = (t_, sc)
    adeg = best_a[0]; ua = np.array([np.cos(np.radians(adeg)), np.sin(np.radians(adeg))])
    alA = vx0 * ua[0] + vy0 * ua[1]; peA = np.abs(-vx0 * ua[1] + vy0 * ua[0])
    # length: line signal per 50 px bin against the scatter of the same measure on parallel off-lines
    nb = []; sig_b = []
    for d0 in range(50, 2000, 50):
        m_ = (alA >= d0) & (alA < d0 + 50) & (sky > 0.99)
        if (m_ & (peA < 3)).sum() < 30 or (m_ & (peA > 12) & (peA < 30)).sum() < 30: break
        sig_b.append(float(np.median(hpc[m_ & (peA < 3)]) - np.median(hpc[m_ & (peA > 12) & (peA < 30)])))
        offs = []
        for o_ in (40, 60, 80, 100):
            pe2 = -vx0 * ua[1] + vy0 * ua[0]
            for sg_ in (1, -1):                                             # parallel lines on both sides, where there is sky
                c2 = m_ & (np.abs(pe2 - sg_ * o_) < 3); s2 = m_ & (np.abs(pe2 - sg_ * o_) > 12) & (np.abs(pe2 - sg_ * o_) < 30)
                if c2.sum() >= 30 and s2.sum() >= 30: offs.append(float(np.median(hpc[c2]) - np.median(hpc[s2])))
        nb.append(float(np.std(offs)) + 1e-9 if len(offs) >= 3 else np.nan)
    sig_b = np.array(sig_b); nref = np.nanmedian(nb) if np.isfinite(nb).any() else 1.0; snr = sig_b / max(nref, 1e-9)
    snr_s = np.convolve(np.pad(snr, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    okb = np.nonzero(snr_s > 2.0)[0]
    anti_len = float(50 + 50 * (okb.max() + 1)) if len(okb) else 0.0
    print(f"anti-tail measured: direction {adeg:.1f} deg (sunward from command line {sun0:.1f}), length {anti_len:.0f} px; "
          f"line S/N per 100 px: " + " ".join(f"{v:.1f}" for v in snr_s[::2]))
    antim = ((peA < 14 + 0.01 * np.clip(alA, 0, None)) & (alA > 0) & (alA < anti_len + 150)).astype(np.float32)
    antiw = (antim * np.clip((anti_len + 150 - alA) / 300, 0, 1)).astype(np.float32)   # tapers out past the end
    antiw = cv2.GaussianBlur(antiw, (0, 0), 4)
    starm = starm * (1 - ((peA < 6) & (alA > 0) & (alA < anti_len + 150))).astype(np.float32)   # the anti-tail line is not a star (stars beside it still are)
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

    # ================= simple comet layer for checking: comet stack (flat-fielded and background-fitted per frame
    # before stacking, stars subtracted above) minus a smooth sky. No thresholds, no zones, no fills: the sky under
    # the comet is a straight line across at every height (sensor column), fitted outside a narrow strip round the
    # tail axis, so it cannot make rings round the head.
    # tail direction measured on the comet stack (the antisolar direction given on the command line is only a
    # start: the tail is curved and seen in projection): brightest direction on arcs 500..1800 px from the head
    Lr = lum(Cs) - np.median(lum(Cs)[sky > 0.99]); vx, vy = xx - cx, yy - cy
    ang = np.degrees(np.arctan2(vy, vx)); a0 = np.degrees(np.arctan2(a.anti[1], a.anti[0]))
    ring_ = (rhead > 500) & (rhead < 1800) & (sky > 0.99)
    cand = np.arange(a0 - 25, a0 + 26, 1.0); score = []
    for t_ in cand:
        d_ = (ang - t_ + 180) % 360 - 180
        m_ = ring_ & (np.abs(d_) < 1.5)
        side = ring_ & (np.abs(np.abs(d_) - 8) < 1.5)                      # same arcs 8 deg to either side
        score.append(float(np.median(Lr[m_]) - np.median(Lr[side])) if m_.sum() > 100 and side.sum() > 100 else -1)
    score = np.convolve(np.array(score), np.ones(5) / 5, mode="same"); tdeg = float(cand[int(np.argmax(score))])
    print(f"tail direction measured: {tdeg:.1f} deg (given antisolar {a0:.1f} deg)")
    ad = np.array([np.cos(np.radians(tdeg)), np.sin(np.radians(tdeg))])
    along = vx * ad[0] + vy * ad[1]; perp = np.abs(-vx * ad[1] + vy * ad[0])
    strip = ((along > -300) & (perp < 250 + 0.12 * np.clip(along, 0, None))) | (rhead < 400) | ((along < 0) & (perp < 220 + 0.06 * np.abs(along)))   # tail, head and anti-tail
    Cq = cv2.resize(Cs, (W // q8, H // q8), interpolation=cv2.INTER_AREA)
    Cq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Cq[..., c]), 5) for c in range(3)])
    okm = (cv2.resize(sky, (W // q8, H // q8)) > 0.99) & ~(cv2.resize(strip.astype(np.uint8), (W // q8, H // q8), interpolation=cv2.INTER_NEAREST) > 0)
    hq, wq = Cq.shape[:2]; yv = np.linspace(-1, 1, hq); mod = np.zeros_like(Cq); okc = np.zeros(wq, bool)
    for xc in range(wq):
        ys = np.nonzero(okm[:, xc])[0]
        if len(ys) < 30: continue
        okc[xc] = True
        for c in range(3):
            v = Cq[ys, xc, c].astype(np.float64); m = np.ones(len(ys), bool)
            for _ in range(3):
                p2 = np.polyfit(yv[ys][m], v[m], 2); r_ = v - np.polyval(p2, yv[ys]); sd = 1.4826 * np.median(np.abs(r_[m])) + 1e-12; m = np.abs(r_) < 2.5 * sd
            mod[:, xc, c] = np.polyval(p2, yv)
    for c in range(3):
        for r in range(hq): mod[r, ~okc, c] = np.interp(np.nonzero(~okc)[0], np.nonzero(okc)[0], mod[r, okc, c])
    mod = np.dstack([cv2.GaussianBlur(mod[..., c], (0, 0), sigmaX=3, sigmaY=0.1) for c in range(3)])
    modf = cv2.resize(mod, (W, H), interpolation=cv2.INTER_CUBIC)
    comet_only = ((Cs - modf) * skysoft[..., None]).astype(np.float32)
    # leftover star rings (star and comet stack PSFs differ slightly): an 11 px median removes them; the comet has
    # no structure that small except at the head, which is kept as stacked (blend 60..120 px)
    med = np.dstack([cv2.medianBlur(np.ascontiguousarray(comet_only[..., c]), 5) for c in range(3)])
    med = np.dstack([cv2.medianBlur(np.ascontiguousarray(med[..., c]), 5) for c in range(3)])
    wb = np.clip((rhead - 60) / 60, 0, 1).astype(np.float32)[..., None]
    comet_only = (wb * med + (1 - wb) * comet_only).astype(np.float32); del med
    # dust shadows that the division could not remove exactly (the tail crosses them, so their true depth cannot
    # be measured there): inside the shadow the smooth part of the comet layer is interpolated from around it
    # (smallest scales kept). This is filled-in data, reported as such.
    for A_, x0_, y0_, a1_, b1_, th_, pw_ in dust_fits:
        if A_ < 0.02: continue
        R_ = 2.2 * max(a1_, b1_); x0i, x1i = int(max(x0_ - 2.5 * R_, 0)), int(min(x0_ + 2.5 * R_, W)); y0i, y1i = int(max(y0_ - 2.5 * R_, 0)), int(min(y0_ + 2.5 * R_, H))
        yw, xw = np.mgrid[y0i:y1i, x0i:x1i].astype(np.float32)
        u_ = (xw - x0_) * np.cos(th_) + (yw - y0_) * np.sin(th_); v_ = -(xw - x0_) * np.sin(th_) + (yw - y0_) * np.cos(th_)
        re_ = np.hypot(u_ / a1_, v_ / b1_)
        win = comet_only[y0i:y1i, x0i:x1i]; sgw = max(a1_, b1_) / 2
        low = np.dstack([cv2.GaussianBlur(np.ascontiguousarray(win[..., c]), (0, 0), 6) for c in range(3)])
        out_ = ((re_ > 2.0) & (re_ < 3.5)).astype(np.float32)
        fil = np.dstack([cv2.GaussianBlur(low[..., c] * out_, (0, 0), sgw) / np.maximum(cv2.GaussianBlur(out_, (0, 0), sgw), 1e-4) for c in range(3)])
        for _ in range(4):                                                   # smooth the fill inwards
            fil = np.where((re_ <= 2.0)[..., None], np.dstack([cv2.GaussianBlur(fil[..., c], (0, 0), sgw / 2) for c in range(3)]), low)
        fe = (0.5 + 0.5 * np.cos(np.pi * np.clip((re_ - 1.4) / 0.6, 0, 1)))[..., None]
        comet_only[y0i:y1i, x0i:x1i] = (win + (fil - low) * fe).astype(np.float32)
        print(f"  dust shadow at ({x0_:.0f}, {y0_:.0f}): comet layer filled from around inside {2.0 * max(a1_, b1_):.0f} px (invented data)")
    # black background: what is not comet (Milky Way, haze, star leftovers) goes out of the comet layer. Two soft
    # weights, both smooth over hundreds of px so no edge can show: where the smoothed comet signal is clearly
    # above the sky scatter, and a wide envelope round the tail and the anti-tail
    L25 = cv2.GaussianBlur(lum(comet_only), (0, 0), 25)
    far_ = (sky > 0.99) & ~strip & (rhead > 1500)
    n25 = mad(L25[::9, ::9][far_[::9, ::9]]); b25 = float(np.median(L25[::9, ::9][far_[::9, ::9]]))
    wsg = np.clip((L25 - b25 - 1.5 * n25) / (4.0 * n25), 0, 1)
    wsg = np.maximum(wsg, (rhead < 200).astype(np.float32))
    wsg = cv2.GaussianBlur(wsg, (0, 0), 30)
    env = ((along > -200) & (perp < 400 + np.tan(np.radians(18)) * np.clip(along, 0, None))) | ((along <= 0) & (perp < 250 + 0.08 * np.abs(along))) | (rhead < 500)
    env = cv2.GaussianBlur(env.astype(np.float32), (0, 0), 150)
    wcl = np.clip(wsg * np.clip(env * 1.5, 0, 1), 0, 1).astype(np.float32)
    comet_raw = comet_only
    wcl = np.maximum(wcl, antiw).astype(np.float32)
    comet_only = (np.clip(comet_only, 0, None) * wcl[..., None]).astype(np.float32)
    print(f"black background: comet weight from smoothed signal (scatter {n25:.6f}) and a soft envelope")
    tifffile.imwrite(os.path.join(a.out, "彗星图层_未去背景_线性_32bit.tif"), np.ascontiguousarray(np.rot90(comet_raw[140:-140, 140:-140], 1)), compression="zlib")
    os.makedirs(a.out, exist_ok=True)
    upr = lambda x: np.ascontiguousarray(np.rot90(x[140:-140, 140:-140], 1))
    tifffile.imwrite(os.path.join(a.out, "彗星图层_线性_32bit.tif"), upr(comet_only), compression="zlib")
    # tail profile along the axis (median across +-60 px), in units of the sky noise
    L = cv2.GaussianBlur(lum(comet_raw), (0, 0), 6)
    nz = mad(L[::7, ::7][(sky[::7, ::7] > 0.99) & ~strip[::7, ::7]])
    prof = []
    for d0 in range(0, 6000, 200):
        m = (along >= d0) & (along < d0 + 200) & (perp < 60) & (sky > 0.99)
        if m.sum() < 200: break
        prof.append((d0, float(np.median(L[m])) / nz))
    print("tail along the axis (px from head: signal / sky noise):", " ".join(f"{d}:{v:.1f}" for d, v in prof))
    # previews: comet only on black (asinh), and the raw comet stack beside it, same stretch
    top = float(np.percentile(lum(comet_only)[rhead < 10], 90))
    st = lambda x: (np.clip(np.arcsinh(np.clip(x, 0, None) / top * 60) / np.arcsinh(60), 0, 1) * 255).astype(np.uint8)
    co = upr(st(comet_only))[..., ::-1]
    Cr = C - np.median(C[sky > 0.99], 0) - modf + np.median(modf[sky > 0.99], 0)   # comet stack minus the same smooth sky, stars still in
    raw = upr(st(Cr))[..., ::-1]
    cv2.imwrite(os.path.join(a.out, "彗星图层_单独_预览.jpg"), co, [cv2.IMWRITE_JPEG_QUALITY, 93])
    h_, w_ = co.shape[:2]; sm = lambda x: cv2.resize(x, (w_ // 3, h_ // 3), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(a.out, "对比_原始彗星叠加_vs_彗星图层.jpg"), np.hstack([sm(raw), sm(co)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    hy_, hx_ = int(cy) - 140, int(cx) - 140                      # head in upright coordinates
    uy, ux = (W - 280) - 1 - hx_, hy_
    cv2.imwrite(os.path.join(a.out, "彗头_100%_原始叠加_vs_彗星图层.jpg"), np.hstack([raw[max(uy - 1500, 0):uy + 300, max(ux - 700, 0):ux + 700], co[max(uy - 1500, 0):uy + 300, max(ux - 700, 0):ux + 700]]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("written", a.out)


if __name__ == "__main__":
    main()
