#!/usr/bin/env python3
"""
Cross-camera sky alignment: the rotation T that maps the star-chain frame of one camera (e.g. the Sony
16 mm, run through meteor_composite.py + calibrate_lens.py) into the chain frame of another (the Nikon
canvas camera), so the first camera's meteors can be laid onto the second camera's sky stack.

Both cameras see the same stars, but with different focal lengths, pixel sizes and distortion, so stars
are turned into unit vectors with each camera's own lens model and matched by triangles of *angular*
side lengths (all triples of the brightest stars; brightness order differs a little between cameras,
so a generous number of the brightest stars is used on the wide camera). The best triangle hypothesis is
the one most stars agree with; it is refined with all matched stars (Kabsch).

  R_cross : Sony camera (frame s) -> Nikon camera (ref frame)
  T       = R_N[ref] @ R_cross @ R_S[s].T           (Sony chain -> Nikon chain), checked on several frames

--per-frame (used for the Sony): every meteor frame is matched to the Nikon reference frame on its own,
so a weak star chain of the wide camera does not matter; frames whose sky does not overlap the reference
frame are skipped (their meteors cannot be on the canvas). The matched stars of all frames then refine the
wide camera's lens (f, k1, k2) against the well-calibrated canvas camera, and every frame is re-matched.
Output: {"T": identity, "R": {frame: rotation into the canvas chain}, "lens": refined src lens}.

Usage:
  python sony_to_nikon.py --src-work SONY_W --src-lens SONY_W/lens.json --dst-work NIKON_W
                          --dst-lens NIKON_W/lens.json --dst-ref NKO_6883 --out SONY_W/cross_T.json
"""
import argparse, json, os
from datetime import datetime
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

import meteor_composite as mc


def load_work(work, lens_path):
    g = np.load(os.path.join(work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    L = json.load(open(lens_path)) if lens_path else dict(focal_px=float(g["f"]), k1=float(g["k1"]), k2=float(g["k2"]))
    L.setdefault("cx", float(g["cx"])); L.setdefault("cy", float(g["cy"]))
    ex = json.load(open(os.path.join(work, "exif.json")))
    return R, L, ex


def vecs(stars, L, n):
    mc.set_lens(L["k1"], L["k2"])
    return mc.to_vec(stars[:n, :2], L["focal_px"], L["cx"], L["cy"])


def all_triangles(V, min_side, max_side):
    idx = np.array(list(combinations(range(len(V)), 3)))
    P = V[idx]                                                        # (T, 3, 3)
    s = np.stack([np.arccos(np.clip((P[:, (m + 1) % 3] * P[:, (m + 2) % 3]).sum(1), -1, 1)) for m in range(3)], 1)
    ok = (s.min(1) > min_side) & (s.max(1) < max_side)
    idx, s = idx[ok], s[ok]
    o = np.argsort(s, 1)
    return np.take_along_axis(idx, o, 1), np.take_along_axis(s, o, 1)


def cross_match(VD, VS, tol, n_tri_d=30, n_tri_s=140, max_side=0.6):
    """rotation R with R @ VS ~ VD (D = narrow canvas camera, S = wide camera)."""
    td, fd = all_triangles(VD[:n_tri_d], 0.02, max_side)
    ts, fs = all_triangles(VS[:n_tri_s], 0.02, max_side)
    pairs = cKDTree(fs).query_ball_point(fd, 2 * tol)
    treeD = cKDTree(VD)
    best, bestn = None, 0
    for i, lst in enumerate(pairs):
        for j in lst:
            R = mc.kabsch(VD[td[i]], VS[ts[j]])
            if np.linalg.det(R) < 0:
                continue
            d, _ = treeD.query((R @ VS.T).T)
            n = int((d < tol).sum())
            if n > bestn:
                best, bestn = R, n
    if best is None:
        return None, dict(n=0)
    R = best
    for t in (3 * tol, 2 * tol, tol, tol):
        d, k = treeD.query((R @ VS.T).T)
        ok = d < t
        R = mc.kabsch(VD[k[ok]], VS[ok])
    d, k = treeD.query((R @ VS.T).T); ok = d < tol
    return R, dict(n=int(ok.sum()), hyp_n=bestn, rms_rad=float(np.sqrt((d[ok] ** 2).mean())))


def refine_lens(obs, L):
    """obs: list of (src pixels (n,2), dst unit vectors (n,3), R0). Fit f, k1, k2 + one rotation per frame
    so the dst star directions land on the src star pixels."""
    from scipy.optimize import least_squares
    x0 = [L["focal_px"], L["k1"], L["k2"]] + [v for _, _, R in obs for v in Rot.from_matrix(R).as_rotvec()]
    def res(x):
        mc.set_lens(x[1], x[2]); out = []
        for i, (px, vd, _) in enumerate(obs):
            R = Rot.from_rotvec(x[3 + 3 * i:6 + 3 * i]).as_matrix()       # src cam -> dst cam
            out.append((mc.to_pix((R.T @ vd.T).T, x[0], L["cx"], L["cy"]) - px).ravel())
        return np.concatenate(out)
    r = least_squares(res, x0, loss="soft_l1", f_scale=1.0)
    e = np.abs(res(r.x)).reshape(-1, 2); e = np.hypot(e[:, 0], e[:, 1])
    return dict(L, focal_px=float(r.x[0]), k1=float(r.x[1]), k2=float(r.x[2]),
                cross_median_err_px=float(np.median(e)), cross_p90_err_px=float(np.percentile(e, 90)))


def per_frame(a, RS, LS, RD, LD, VD, stars_of):
    """match every meteor frame directly; refine the src lens on the matches; match again."""
    g = np.load(os.path.join(a.src_work, "geometry.npz"))
    names = [str(x) for x in g["meteors"]]
    for it in range(2):
        tol = 2.5 / LS["focal_px"]
        res, obs = {}, []
        for s in names:
            st = stars_of(s)
            if st is None or len(st) < 30:
                continue
            VS = vecs(st, LS, 500)
            Rx, info = cross_match(VD, VS, tol)
            if Rx is None or info["n"] < 25:
                print(f"  {s}: no overlap ({info.get('n')})"); continue
            d, k = cKDTree(VD).query((Rx @ VS.T).T); ok = d < tol
            obs.append((st[:500, :2][ok], VD[k[ok]], Rx))
            res[s] = (Rx, dict(info, rms_src_px=info["rms_rad"] * LS["focal_px"]))
            print(f"  pass {it}: {s}: n={info['n']} rms={info['rms_rad'] * LS['focal_px']:.2f} src px", flush=True)
        if it == 0:
            LS = refine_lens(obs, LS)
            print("  refined src lens:", {k: round(v, 5) if isinstance(v, float) else v for k, v in LS.items()})
    R = {s: (RD[a.dst_ref] @ Rx).tolist() for s, (Rx, _) in res.items()}
    json.dump(dict(T=np.eye(3).tolist(), R=R, lens=LS, dst_ref=a.dst_ref,
                   dst_geometry=os.path.join(a.dst_work, "geometry.npz"), src_work=a.src_work,
                   matches={s: i for s, (_, i) in res.items()}), open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(R)} frames matched")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-work", required=True); ap.add_argument("--src-lens")
    ap.add_argument("--dst-work", required=True); ap.add_argument("--dst-lens")
    ap.add_argument("--dst-ref", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-check", type=int, default=6, help="number of src frames (closest in time) to match")
    ap.add_argument("--per-frame", action="store_true", help="match every meteor frame directly (see above)")
    a = ap.parse_args()
    RS, LS, exS = load_work(a.src_work, a.src_lens)
    RD, LD, exD = load_work(a.dst_work, a.dst_lens)
    t_ref = datetime.fromisoformat(exD[a.dst_ref][0]).timestamp()
    VD = vecs(np.load(os.path.join(a.dst_work, "cache", a.dst_ref + "_stars.npy")), LD, 300)
    if a.per_frame:
        def stars_of(n):
            p = os.path.join(a.src_work, "cache", n + "_layer.npz")
            return np.load(p)["stars"] if os.path.exists(p) else None
        return per_frame(a, RS, LS, RD, LD, VD, stars_of)
    tol = 2.5 / LS["focal_px"]                                        # ~2.5 half-res px of the wide camera
    have = [n for n in RS if os.path.exists(os.path.join(a.src_work, "cache", n + "_stars.npy"))]
    have.sort(key=lambda n: abs(datetime.fromisoformat(exS[n][0]).timestamp() - t_ref))
    Ts, rep = [], []
    for s in have[:3 * a.n_check]:
        VS = vecs(np.load(os.path.join(a.src_work, "cache", s + "_stars.npy")), LS, 500)
        Rx, info = cross_match(VD, VS, tol)
        print(f"  {s} ({exS[s][0]}): {info}", flush=True)
        if Rx is None or info["n"] < 25:
            continue
        T = RD[a.dst_ref] @ Rx @ RS[s].T
        Ts.append(T); rep.append(dict(frame=s, **info, rms_dst_px=info["rms_rad"] * LD["focal_px"]))
        if len(Ts) >= a.n_check:
            break
    if not Ts:
        raise SystemExit("no cross match")
    q = Rot.from_matrix(np.array(Ts)).mean()
    T = q.as_matrix()
    spread = [float(np.degrees((Rot.from_matrix(t) * q.inv()).magnitude()) * 3600) for t in Ts]
    for r, sp in zip(rep, spread):
        r["dev_arcsec"] = sp
    print("T deviation per frame (arcsec):", np.round(spread, 1))
    json.dump(dict(T=T.tolist(), dst_ref=a.dst_ref, dst_geometry=os.path.join(a.dst_work, "geometry.npz"),
                   src_work=a.src_work, matches=rep), open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
