"""
Leftover vignetting of the stacked sky as an off-centre ELLIPTICAL radial profile (r^2..r^8) plus a degree-2 plane,
fitted jointly and robustly on the star-free sky (q8 binned, double median 5) with the comet (from its layer), the
horizon band and outliers left out. Replaces the circular profile round the frame centre, which left crescents
because the real one is off-centre and elliptical (35 mm: centre ~180 px left of the middle, axis ratio ~0.82).
Works in the upright frame (rot90 of the sensor frame, as the layers) and returns the model in the sensor frame.
"""
import numpy as np, cv2, tifffile, os


def fit(S, sky, comet_layer_dir, q=8, log=print):
    H, W = S.shape[:2]
    Sq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
    for _ in range(2): Sq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Sq[..., c]), 5) for c in range(3)])
    skq = cv2.resize(sky.astype(np.float32), (W // q, H // q)) > 0.99
    Su = np.ascontiguousarray(np.rot90(Sq, 1)); sk = np.ascontiguousarray(np.rot90(skq, 1)); h, w = sk.shape
    cm = np.zeros((h, w), bool)
    p = os.path.join(comet_layer_dir, "彗星图层_线性_32bit.tif") if comet_layer_dir else None
    if p and os.path.exists(p):
        cl = tifffile.imread(p).astype(np.float32).mean(2)
        full = np.zeros((h * q, w * q), np.float32); hh, ww = min(cl.shape[0], h * q - 140), min(cl.shape[1], w * q - 140)
        full[140:140 + hh, 140:140 + ww] = cl[:hh, :ww]
        cq = cv2.GaussianBlur(cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 3)
        cm = cv2.dilate((cq > 0.0002).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    hz = np.zeros_like(sk)
    for x in range(w):
        ys = np.where(sk[:, x])[0]
        if len(ys): hz[max(ys.max() - 50, 0):, x] = True
    ok = cv2.erode((sk & ~cm & ~hz).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64); R0 = np.hypot(w / 2, h / 2)

    def design(cx, cy, e, Y_=yy, X_=xx):
        r2 = ((X_ - cx) ** 2 + ((Y_ - cy) / e) ** 2) / R0 ** 2
        X = (X_ - w / 2) / w; Y = (Y_ - h / 2) / h
        return np.stack([r2, r2 ** 2, r2 ** 3, r2 ** 4, np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1)

    def lsq(cx, cy, e, m, y):
        A = design(cx, cy, e)[m]; c, *_ = np.linalg.lstsq(A, y[m], rcond=None); return c, A @ c
    L = Su.mean(2); sub = np.zeros((h, w), bool); sub[::3, ::3] = True; m = ok.copy(); cx, cy, e = w / 2, h / 2, 1.0
    for it in range(3):
        ms = m & sub
        for step in (16, 8, 4, 2, 1):
            best = None
            es = (0.8, 0.9, 1.0, 1.1, 1.25) if (step == 16 and it == 0) else (e * 0.96, e, e / 0.96)
            for e_ in es:
                for cx_ in cx + step * np.arange(-3, 4):
                    for cy_ in cy + step * np.arange(-3, 4):
                        c, pr = lsq(cx_, cy_, e_, ms, L); r = float(np.mean(np.abs(L[ms] - pr)))
                        if best is None or r < best[0]: best = (r, cx_, cy_, e_)
            _, cx, cy, e = best
        c, pr = lsq(cx, cy, e, m, L); res = L - design(cx, cy, e) @ c
        s = 1.4826 * np.median(np.abs(res[m])); m = ok & (np.abs(res) < 3 * s)
    model = np.zeros_like(Su)
    for k in range(3):
        c, _ = lsq(cx, cy, e, m, Su[..., k]); model[..., k] = design(cx, cy, e) @ c
    # below the fitted area (horizon band, ground) the polynomial is not extrapolated: each column keeps the model
    # value at the lower edge of the fitted sky (r^8 terms blow up outside the data and drew patches by the horizon)
    fitted = cv2.dilate(ok.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # lower edge of the fitted sky per column, smoothed across columns (the tree's notch removed by a wide max
    # filter, then a median) so the freeze line follows the ridge, not the tree: no vertical box above the tree
    lo = np.array([np.where(fitted[:, x])[0].max() if fitted[:, x].any() else -1 for x in range(w)], float)
    good = lo >= 0
    if good.any():
        lo[~good] = np.interp(np.where(~good)[0], np.where(good)[0], lo[good])
        lo = cv2.dilate(lo.reshape(1, -1).astype(np.float32), np.ones((1, 61), np.uint8)).ravel()
        lo = cv2.erode(lo.reshape(1, -1), np.ones((1, 61), np.uint8)).ravel()
        lo = np.convolve(np.pad(lo, 30, mode="edge"), np.ones(61) / 61, mode="valid")
        lo = np.minimum(lo, np.array([np.where(sk[:, x])[0].max() if sk[:, x].any() else 0 for x in range(w)], float))
        for x in range(w):
            yl = int(lo[x]); model[yl + 1:, x] = model[yl, x]
    res = Su - model; lvl = float(np.median(np.abs(L[ok])) + 1e-9)
    log(f"elliptical vignetting: centre ({q * cx:.0f}, {q * cy:.0f}) upright px (frame middle {q * w / 2:.0f}, {q * h / 2:.0f}), "
        f"axis ratio {e:.3f}; model range G {1e3 * np.percentile(model[..., 1][ok], 1):.3f}..{1e3 * np.percentile(model[..., 1][ok], 99):.3f} e-3, "
        f"residual G 2..98% {1e3 * np.percentile(res[..., 1][ok], 2):.3f}..{1e3 * np.percentile(res[..., 1][ok], 98):.3f} e-3")
    ms_ = np.rot90(model, -1)                                                     # back to the sensor frame
    full = cv2.resize(np.ascontiguousarray(ms_), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    full -= np.median(full[sky > 0.99], 0)
    return full, dict(centre_upright=[q * cx, q * cy], axis_ratio=e)
