#!/usr/bin/env python3
"""
Combine the 35 mm and 50 mm stacks of the same night on the 35 mm canvas (wider: the whole tail fits).

The 50 mm stacks are resampled into the 35 mm frame through the two plate solutions (sky directions), the comet stack
additionally shifted by the comet's motion between the two reference times. Before combining, each stack gets its own
leftover-ring correction (as in comet_layers_psd.py). The 50 mm data are scaled to the 35 mm brightness with the comet
itself (median ratio over the bright part of the tail), then both are averaged with inverse-variance weights; the 50 mm
weight is tapered over 250 px at the edge of its field so there is no seam.

Writes WORK/OUTTAG/{OUTTAG}_star_p_linear32.tif, _cometfull_linear32.tif (35 mm background added back, as the inputs),
and copies the 35 mm ground stack, sky mask and geometry, so comet_layers_psd.py runs on OUTTAG with the 35 mm frames.

Usage: combine_35_50.py WORK TAG35 FR35 REF35 SOLVE35 TAG50 FR50 REF50 SOLVE50 OUTTAG [--dust50 X Y R]
"""
import argparse, json, math, os, shutil, sys
from datetime import datetime, timedelta
import numpy as np, cv2, tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "pipeline"))
import meteor_composite as mc  # noqa: E402
from comet_ephem import comet_radec  # noqa: E402


def load(work, tag, fr, ref, kind):
    x = np.nan_to_num(tifffile.imread(os.path.join(work, tag, f"{tag}_{kind}_linear32.tif")).astype(np.float32))
    H, W = x.shape[:2]
    bg = cv2.resize(np.load(os.path.join(fr, ref + "_bg16.npy")), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return x, bg


def ring_fit(S, bg, skyf, cx, cy, ad):
    H, W = S.shape[:2]; q = 8
    Sq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
    Sq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Sq[..., c]), 5) for c in range(3)])
    yq, xq = np.mgrid[0:H // q, 0:W // q]; xq = (xq + .5) * q; yq = (yq + .5) * q
    rq = np.hypot(xq - W / 2, yq - H / 2) / np.hypot(W / 2, H / 2)
    rh = np.hypot(xq - cx, yq - cy); cq = ((xq - cx) * ad[0] + (yq - cy) * ad[1]) / np.maximum(rh, 1)
    ok = (cv2.resize(skyf, (W // q, H // q)) > 0.99) & ~((cq > np.cos(np.radians(35))) | (rh < 600) | ((cq < -np.cos(np.radians(10))) & (rh < 1600)))
    edges = np.linspace(0, 1, 41); rc = .5 * (edges[1:] + edges[:-1])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); rr = np.hypot(xx - W / 2, yy - H / 2) / np.hypot(W / 2, H / 2)
    ring = np.zeros_like(S)
    for c in range(3):
        med = np.full(len(rc), np.nan); cnt = np.zeros(len(rc))
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            m = ok & (rq >= lo) & (rq < hi); cnt[i] = m.sum()
            if cnt[i] > 30: med[i] = np.median(Sq[..., c][m])
        g = np.isfinite(med); A = np.stack([rc ** k for k in range(0, 9, 2)], 1)
        coef, *_ = np.linalg.lstsq(A[g] * np.sqrt(cnt[g])[:, None], med[g] * np.sqrt(cnt[g]), rcond=None)
        prof = sum(coef[k] * rr ** (2 * k) for k in range(5)).astype(np.float32)
        ring[..., c] = prof - float(np.median(prof))
    return ring


def solve_model(path):
    J = json.load(open(path)); L = J["lens"]
    return np.array(J["R_cam_to_cel"]), L


def full_to_vec(xf, yf, R, L):
    mc.set_lens(L["k1"], L["k2"])
    pts = np.stack([(xf - 0.5) / 2, (yf - 0.5) / 2], 1)                  # full px -> half px of the solution
    v = mc.to_vec(pts, L["focal_px"], L["cx"], L["cy"])
    return v @ R.T


def vec_to_full(w, R, L):
    mc.set_lens(L["k1"], L["k2"])
    p = mc.to_pix(w @ R, L["focal_px"], L["cx"], L["cy"])
    return 2 * p[:, 0] + 0.5, 2 * p[:, 1] + 0.5


def rot_about(w, ra0, de0, dra, dde):
    """move directions by the comet's motion (small): rotate (ra0, de0) to (ra0 + dra, de0 + dde)"""
    def u(ra, de):
        ra, de = math.radians(ra), math.radians(de); return np.array([math.cos(de) * math.cos(ra), math.cos(de) * math.sin(ra), math.sin(de)])
    a = u(ra0, de0); b = u(ra0 + dra, de0 + dde); k = np.cross(a, b); s = np.linalg.norm(k); c = float(a @ b)
    if s < 1e-12: return w
    k /= s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rm = np.eye(3) + s * K + (1 - c) * K @ K
    return w @ Rm.T


def mid_time(geo, ref, utc_offset=8.0):
    f = next(f for f in geo["frames"] if f["name"] == ref)
    t = datetime.fromisoformat(f["t"])
    return t - timedelta(hours=utc_offset) + timedelta(seconds=f["exp"] / 2)


def main():
    ap = argparse.ArgumentParser()
    for k in ("work", "tag35", "fr35", "ref35", "solve35", "tag50", "fr50", "ref50", "solve50", "outtag"): ap.add_argument(k)
    ap.add_argument("--anti35", nargs=2, type=float, default=[0.966, -0.258]); ap.add_argument("--anti50", nargs=2, type=float, default=[0.97, -0.23])
    ap.add_argument("--dust50", nargs=3, type=float, default=None)
    a = ap.parse_args()
    g35 = json.load(open(os.path.join(a.work, a.tag35, "geometry.json"))); g50 = json.load(open(os.path.join(a.work, a.tag50, "geometry.json")))
    hx, hy = g35["comet_ref_half"]; cx35, cy35 = 2 * hx + .5, 2 * hy + .5
    hx, hy = g50["comet_ref_half"]; cx50, cy50 = 2 * hx + .5, 2 * hy + .5
    sky35 = cv2.imread(os.path.join(a.work, a.tag35, "skymask_ref_half.png"), 0) > 0
    sky50 = cv2.imread(os.path.join(a.work, a.tag50, "skymask_ref_half.png"), 0) > 0
    R35, L35 = solve_model(a.solve35); R50, L50 = solve_model(a.solve50)
    t35 = mid_time(g35, a.ref35); t50 = mid_time(g50, a.ref50)
    ra35, de35, *_ = comet_radec(t35); ra50, de50, *_ = comet_radec(t50)
    print(f"reference times (UTC) 35 mm {t35}, 50 mm {t50}; comet moved {ra50 - ra35:+.4f} deg RA, {de50 - de35:+.4f} deg Dec")

    dust_ratio50 = None
    if a.dust50:
        st50, _ = load(a.work, a.tag50, a.fr50, a.ref50, "star_p"); H5, W5 = st50.shape[:2]
        dx_, dy_, dr_ = a.dust50; q = 4
        Lq = cv2.medianBlur(cv2.resize(st50.mean(2), (W5 // q, H5 // q), interpolation=cv2.INTER_AREA), 5)
        yq, xq = np.mgrid[0:H5 // q, 0:W5 // q]; dq = np.hypot(xq * q - dx_, yq * q - dy_)
        outm = ((dq > dr_) & (dq < 2.2 * dr_)).astype(np.float32); sig = dr_ / q / 2
        clean = cv2.GaussianBlur(Lq * outm, (0, 0), sig) / np.maximum(cv2.GaussianBlur(outm, (0, 0), sig), 1e-6)
        ratio = np.clip(cv2.GaussianBlur(Lq, (0, 0), 2) / np.maximum(clean, 1e-6), 0.6, 1.0)
        ratio = 1 - (1 - ratio) * np.clip((1.15 * dr_ - dq) / (0.3 * dr_), 0, 1)
        dust_ratio50 = cv2.resize(ratio.astype(np.float32), (W5, H5), interpolation=cv2.INTER_CUBIC); del st50
        print(f"50 mm dust shadow: deepest {100 * (1 - ratio.min()):.1f}% divided out")
    out = {}
    for kind in ("star_p", "cometfull"):
        s35, bg35 = load(a.work, a.tag35, a.fr35, a.ref35, kind); s50, bg50 = load(a.work, a.tag50, a.fr50, a.ref50, kind)
        H, W = s35.shape[:2]; H5, W5 = s50.shape[:2]
        if a.dust50:
            s50 = s50 / dust_ratio50[..., None]
        x35 = s35 - bg35; x50 = s50 - bg50
        skyf35 = cv2.resize(sky35.astype(np.float32), (W, H)); skyf50 = cv2.resize(sky50.astype(np.float32), (W5, H5))
        x35 -= ring_fit(x35, bg35, skyf35, cx35, cy35, np.array(a.anti35) / np.linalg.norm(a.anti35))
        x50 -= ring_fit(x50, bg50, skyf50, cx50, cy50, np.array(a.anti50) / np.linalg.norm(a.anti50))
        # map: 35 mm full px -> sky -> (comet motion for the comet stack) -> 50 mm full px
        mapx = np.empty((H, W), np.float32); mapy = np.empty((H, W), np.float32)
        xs = np.arange(W, dtype=np.float64)
        for y0 in range(0, H, 256):
            yb = np.arange(y0, min(H, y0 + 256), dtype=np.float64)
            X, Y = np.meshgrid(xs, yb); w = full_to_vec(X.ravel(), Y.ravel(), R35, L35)
            if kind == "cometfull":
                w = rot_about(w, ra35, de35, ra50 - ra35, de50 - de35)
            px, py = vec_to_full(w, R50, L50)
            mapx[y0:y0 + len(yb)] = px.reshape(X.shape); mapy[y0:y0 + len(yb)] = py.reshape(X.shape)
        # 50 mm is finer (21" vs 30" per px): smooth to the 35 mm pixel before sampling
        sc = float(np.hypot(np.gradient(mapx, axis=1), np.gradient(mapy, axis=1))[H // 2, W // 2])
        x50s = cv2.GaussianBlur(x50, (0, 0), max(0.5 * (sc - 1), 0.01)) if sc > 1 else x50
        r50 = cv2.remap(x50s, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        inside = np.isfinite(r50[..., 1]) & (cv2.remap(skyf50, mapx, mapy, cv2.INTER_LINEAR, borderValue=0) > 0.99)
        out[kind] = (x35, r50, inside, bg35, skyf35, sc)
        print(f"{kind}: 50 mm field covers {100 * inside.mean():.0f}% of the 35 mm frame; 50 mm px per 35 mm px {sc:.2f}")

    # brightness scale from the comet (the 35 and 50 mm stacks are in different exposure units)
    x35c, r50c, ins, bg35, skyf35, sc = out["cometfull"]
    L35 = cv2.GaussianBlur(x35c.mean(2), (0, 0), 6); L50 = cv2.GaussianBlur(np.nan_to_num(r50c).mean(2), (0, 0), 6)
    yy, xx = np.mgrid[0:L35.shape[0], 0:L35.shape[1]]; rh = np.hypot(xx - cx35, yy - cy35)
    lv = np.percentile(L35[ins & skyf35.astype(bool)], 99.0)
    sel = ins & (L35 > 0.15 * lv) & (rh > 15) & (rh < 900)
    # per colour channel: the two lenses / exposures differ in brightness and slightly in colour
    k = np.array([float(np.median(cv2.GaussianBlur(x35c[..., c], (0, 0), 6)[sel] /
                                  np.maximum(cv2.GaussianBlur(np.nan_to_num(r50c[..., c]), (0, 0), 6)[sel], 1e-9))) for c in range(3)], np.float32)
    print(f"brightness scale 50 -> 35 mm per channel R G B from {sel.sum()} comet pixels: x{k[0]:.3f} x{k[1]:.3f} x{k[2]:.3f}")

    def noise(img, m):
        d = np.diff(img[::3, ::3, 1], axis=1); mm = m[::3, ::3][:, 1:] & m[::3, ::3][:, :-1]
        v = d[mm & np.isfinite(d)]; return float(1.4826 * np.median(np.abs(v - np.median(v))) / math.sqrt(2))

    wd = os.path.join(a.work, a.outtag); os.makedirs(wd, exist_ok=True)
    report = dict(scale_50_to_35_rgb=k.tolist())
    for kind, (x35, r50, ins, bg35, skyf35, sc) in out.items():
        r50 = r50 * k
        n35 = noise(x35, ins & (skyf35 > 0.99)); n50 = noise(np.nan_to_num(r50), ins & (skyf35 > 0.99))
        dist = cv2.distanceTransform(ins.astype(np.uint8), cv2.DIST_L2, 5)
        taper = np.clip(dist / 250.0, 0, 1)
        w35 = 1 / n35 ** 2; w50 = taper / n50 ** 2
        comb = (x35 * w35 + np.nan_to_num(r50) * w50[..., None]) / (w35 + w50)[..., None]
        nc = noise(comb, ins & (dist > 300) & (skyf35 > 0.99))
        print(f"{kind}: noise 35 mm {n35:.5f}, 50 mm (resampled, scaled) {n50:.5f}, combined {nc:.5f} in the overlap")
        report[kind] = dict(noise35=n35, noise50=n50, noise_combined=nc)
        tifffile.imwrite(os.path.join(wd, f"{a.outtag}_{kind}_linear32.tif"), (comb + bg35).astype(np.float32), photometric="rgb",
                         compression="zlib")
    for f in ("geometry.json", "skymask_ref_half.png"):
        shutil.copy(os.path.join(a.work, a.tag35, f), os.path.join(wd, f))
    shutil.copy(os.path.join(a.work, a.tag35, f"{a.tag35}_ground_p_linear32.tif"), os.path.join(wd, f"{a.outtag}_ground_p_linear32.tif"))
    json.dump(report, open(os.path.join(wd, "combine_report.json"), "w"), indent=1)
    print("written", wd)


if __name__ == "__main__":
    main()
