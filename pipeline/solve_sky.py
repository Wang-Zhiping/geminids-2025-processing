#!/usr/bin/env python3
"""
Absolute sky orientation of one frame from a star catalogue ("plate solving" for a wide fixed-tripod frame).

The rest of the pipeline only needs rotations *between* frames. The radiant test of the meteor review, and any
overlay of catalogue stars or of a radiant, need the rotation from the camera frame to celestial (RA/Dec, J2000)
coordinates. This tool finds it without a first guess:

  1. stars in the frame (half-size luminance, meteor_composite.find_stars), turned into unit vectors with the
     camera model of the pipeline (pinhole + radial k1, k2; principal point at the centre)
  2. catalogue stars (BSC5 CSV: hr,name,ra_deg,dec_deg,vmag) as unit vectors
  3. every pair of the brightest frame stars is compared with every pair of bright catalogue stars of the same
     angular separation; each candidate pair gives a rotation (Kabsch on the two vectors and their cross product);
     the rotation under which most frame stars land on a catalogue star wins
  4. refinement with all matched stars, tolerance shrinking; optionally (--fit-lens) the focal length and k1, k2
     are fitted to the catalogue at the same time - an independent check of the lens model (no time involved)

Output: JSON with R (camera -> celestial; rows of the matrix), lens, number of matched stars, residuals in px and
arcmin; an overlay JPEG (catalogue stars circled, bright ones named, optional radiant) for a check at 100 %.

Usage:
  python solve_sky.py --raw FRAME.NEF --pixel-um 5.967 --catalog bsc5_j2000.csv --out OUT_PREFIX
                      [--focal-mm 14] [--lens lens.json | --k1 K1 --k2 K2] [--fit-lens] [--radiant 48.3 57.6]
"""
import argparse, csv, itertools, json, math, os

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

import meteor_composite as mc


def uv(ra, de):
    ra, de = np.radians(ra), np.radians(de)
    return np.column_stack([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])


def rot_from_pair(a1, a2, b1, b2):
    """R with R @ a ~ b for two vector pairs (a in camera, b in sky), via an orthonormal triad."""
    def triad(p, q):
        x = p; z = np.cross(p, q); z /= np.linalg.norm(z); y = np.cross(z, x)
        return np.column_stack([x, y, z])
    return triad(b1, b2) @ triad(a1, a2).T


def load_catalog(path, vmax):
    hr, nm, ra, de, v = [], [], [], [], []
    for r in csv.DictReader(open(path)):
        m = float(r["vmag"])
        if m <= vmax:
            hr.append(int(r["hr"])); nm.append(r["name"]); ra.append(float(r["ra_deg"])); de.append(float(r["dec_deg"])); v.append(m)
    o = np.argsort(v)
    return dict(hr=np.array(hr)[o], name=np.array(nm)[o], ra=np.array(ra)[o], dec=np.array(de)[o], v=np.array(v)[o],
                vec=uv(np.array(ra)[o], np.array(de)[o]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--catalog", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pixel-um", type=float, required=True); ap.add_argument("--focal-mm", type=float)
    ap.add_argument("--focal-px", type=float, help="half-size focal length in px (overrides --focal-mm)")
    ap.add_argument("--lens", help="JSON with focal_px, k1, k2 (half-size), e.g. from calibrate_lens.py")
    ap.add_argument("--k1", type=float, default=0.0); ap.add_argument("--k2", type=float, default=0.0)
    ap.add_argument("--fit-lens", action="store_true", help="fit focal length, k1, k2 to the catalogue as well")
    ap.add_argument("--vmax", type=float, default=5.0, help="faintest catalogue star used for matching")
    ap.add_argument("--n-img", type=int, default=150, help="brightest frame stars used")
    ap.add_argument("--radiant", nargs=2, type=float, help="RA Dec (deg) to mark on the overlay")
    a = ap.parse_args()

    rgb = mc.decode(a.raw); L = mc.lum(rgb); H, W = L.shape
    cx, cy = (W - 1) / 2, (H - 1) / 2
    if a.lens:
        J = json.load(open(a.lens)); J = J.get("lens", J); f = float(J["focal_px"]); k1, k2 = float(J["k1"]), float(J["k2"])
    else:
        fmm = a.focal_mm if a.focal_mm else mc.exif_info(a.raw)[1]
        f = a.focal_px if a.focal_px else 1000 * fmm / (2 * a.pixel_um); k1, k2 = a.k1, a.k2
    mc.set_lens(k1, k2)
    st = mc.find_stars(L, n=a.n_img)
    xy = st[:, :2]
    print(f"frame {os.path.basename(a.raw)}: {W}x{H} half-size, {len(xy)} stars, start f={f:.1f} px k1={k1:+.4f} k2={k2:+.4f}")

    cat = load_catalog(a.catalog, a.vmax); tree = cKDTree(cat["vec"])
    bright = np.nonzero(cat["v"] <= 3.2)[0]
    cb = cat["vec"][bright]
    sep_c = np.degrees(np.arccos(np.clip(cb @ cb.T, -1, 1)))
    iu = np.triu_indices(len(bright), 1); pair_sep = sep_c[iu]; order = np.argsort(pair_sep)
    pair_sep_s = pair_sep[order]; pi_s, pj_s = iu[0][order], iu[1][order]

    def score(R, V, tol_deg):
        d, j = tree.query((R @ V.T).T, distance_upper_bound=2 * math.sin(math.radians(tol_deg) / 2))
        ok = np.isfinite(d)
        return ok.sum(), ok, j

    V = mc.to_vec(xy, f, cx, cy)
    nb = min(12, len(V)); best = (0, None)
    tol0 = 0.6        # deg: covers a few % of focal-length error and the uncorrected distortion at 14 mm
    for i, j in itertools.combinations(range(nb), 2):
        s = math.degrees(math.acos(np.clip(V[i] @ V[j], -1, 1)))
        lo, hi = np.searchsorted(pair_sep_s, [s * 0.97 - tol0, s * 1.03 + tol0])
        for k in range(lo, hi):
            p, q = cb[pi_s[k]], cb[pj_s[k]]
            for b1, b2 in ((p, q), (q, p)):
                R = rot_from_pair(V[i], V[j], b1, b2)
                n, _, _ = score(R, V[:60], tol0)
                if n > best[0]:
                    best = (n, R)
    if best[1] is None or best[0] < 8:
        raise SystemExit(f"no solution (best {best[0]} stars)")
    R = best[1]; print(f"initial: {best[0]} of {min(60, len(V))} bright frame stars on catalogue stars")

    for tol in (0.4, 0.25, 0.15, 0.1, 0.07):
        V = mc.to_vec(xy, f, cx, cy)
        n, ok, jj = score(R, V, tol)
        if n < 6:
            break
        A, B = V[ok], cat["vec"][jj[ok]]
        if a.fit_lens and n >= 25:
            x0 = np.r_[math.log(f), k1, k2, Rot.from_matrix(R).as_rotvec()]
            def res(x):
                mc.set_lens(x[1], x[2]); Rr = Rot.from_rotvec(x[3:]).as_matrix()
                return (mc.to_pix((Rr.T @ B.T).T, math.exp(x[0]), cx, cy) - xy[ok]).ravel()
            r = least_squares(res, x0, loss="soft_l1", f_scale=1.0, max_nfev=200)
            f, k1, k2 = math.exp(r.x[0]), r.x[1], r.x[2]; mc.set_lens(k1, k2); R = Rot.from_rotvec(r.x[3:]).as_matrix()
        else:
            R = mc.kabsch(B, A)            # R @ A ~ B
        print(f"  tol {tol:.2f} deg: {n} matches  f={f:.1f} k1={k1:+.4f} k2={k2:+.4f}")

    V = mc.to_vec(xy, f, cx, cy); n, ok, jj = score(R, V, 0.07)
    proj = mc.to_pix((R.T @ cat["vec"][jj[ok]].T).T, f, cx, cy)
    rp = np.linalg.norm(proj - xy[ok], axis=1)
    ang = np.degrees(np.arccos(np.clip(np.sum((R @ V[ok].T).T * cat["vec"][jj[ok]], 1), -1, 1))) * 60
    # where in the frame are the matches (corners matter for a wide lens)
    rr = np.hypot(xy[ok, 0] - cx, xy[ok, 1] - cy) / math.hypot(cx, cy)
    out = dict(frame=os.path.basename(a.raw), size_half=[W, H], R_cam_to_cel=R.tolist(),
               lens=dict(focal_px=f, k1=k1, k2=k2, cx=cx, cy=cy, fitted=bool(a.fit_lens)),
               matched=int(n), frame_stars=int(len(xy)), catalog_vmax=a.vmax,
               resid_px_median=float(np.median(rp)), resid_px_p90=float(np.percentile(rp, 90)),
               resid_arcmin_median=float(np.median(ang)), resid_px_median_outer=float(np.median(rp[rr > 0.6])) if (rr > 0.6).sum() >= 5 else None,
               matched_outer=int((rr > 0.6).sum()),
               centre_radec=[float(v) for v in np.degrees([math.atan2(*(R @ np.array([0, 0, 1.0]))[[1, 0]]) % (2 * math.pi),
                                                           math.asin((R @ np.array([0, 0, 1.0]))[2])])])
    json.dump(out, open(a.out + "_solve.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "R_cam_to_cel"}, indent=1))

    # overlay for the check at 100 %
    img = np.arcsinh(30 * np.clip((L - np.percentile(L, 5)) / (np.percentile(L, 99.8) - np.percentile(L, 5)), 0, None)) / math.asinh(30)
    img = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    vis = (R.T @ cat["vec"].T).T; fr = vis[:, 2] > 0.05
    pp = mc.to_pix(vis[fr], f, cx, cy); idx = np.nonzero(fr)[0]
    for (x, y), k in zip(pp, idx):
        if 0 <= x < W and 0 <= y < H and cat["v"][k] <= 4.5:
            rad = int(4 + 3 * max(0, 4.5 - cat["v"][k]))
            cv2.circle(img, (int(round(x)), int(round(y))), rad, (0, 200, 255), 1, cv2.LINE_AA)
            if cat["v"][k] <= 2.6 and cat["name"][k].strip():
                cv2.putText(img, cat["name"][k].strip(), (int(x) + rad + 2, int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    for (x, y) in xy[ok]:
        cv2.drawMarker(img, (int(round(x)), int(round(y))), (80, 255, 80), cv2.MARKER_CROSS, 6, 1)
    if a.radiant:
        rv = R.T @ uv(*a.radiant)[0]
        off = math.degrees(math.acos(np.clip(rv[2], -1, 1)))
        corner = math.degrees(math.acos(mc.to_vec(np.array([[0.0, 0.0]]), f, cx, cy)[0, 2]))
        if off < corner:
            x, y = mc.to_pix(rv[None], f, cx, cy)[0]
            inside = 0 <= x < W and 0 <= y < H
            if inside:
                cv2.drawMarker(img, (int(x), int(y)), (60, 60, 255), cv2.MARKER_STAR, 30, 2)
            print(f"radiant {off:.1f} deg from the frame centre (corner {corner:.1f} deg); px ({x:.0f}, {y:.0f}), inside frame: {inside}")
        else:
            # direction towards the radiant along the frame edge, for orientation
            pa = math.degrees(math.atan2(rv[1], rv[0]))
            print(f"radiant {off:.1f} deg from the frame centre, outside the field (corner {corner:.1f} deg); "
                  f"direction in the frame: {pa:.0f} deg (0 = +x right, 90 = +y down)")
        out["radiant_offaxis_deg"] = off
        json.dump(out, open(a.out + "_solve.json", "w"), indent=1)
    cv2.imwrite(a.out + "_overlay.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("->", a.out + "_solve.json", a.out + "_overlay.jpg")


if __name__ == "__main__":
    main()
