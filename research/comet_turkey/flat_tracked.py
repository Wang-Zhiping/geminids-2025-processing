#!/usr/bin/env python3
"""
Synthetic flat for a lens from night frames of a tracked mount (stars stay put, so a plain median keeps them;
frames from more than one pointing or site help). Same model as pipeline/flat_model.py:
  log V = a r^2 + b r^4 + c r^6  (+ plane x, y for the residual sky gradient, discarded)
per Bayer channel, times a dust map: the small-scale part (< ~60 px) of the median residual, which holds the
shadows of dust on the sensor and nothing large-scale.

Sky mask per frame: horizon per row (dark ground on the left of the sensor, as in stack_tracked.py), objects
much darker than the sky near the horizon (trees) removed, and a disc around the comet head masked.

Usage: flat_tracked.py --raws R1 .. --out FLAT.npy [--comet-half X Y [X Y ..]] [--n 60]
"""
import argparse, json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "pipeline"))
from landscape_stack import raw_info, read_cfa  # noqa: E402


def sky_mask_half(half):
    H2, W2 = half.shape
    sm = cv2.GaussianBlur(half, (0, 0), 6)
    s8 = cv2.GaussianBlur(np.log(np.clip(half, 1, None)), (0, 0), 8)
    gx = cv2.Sobel(s8, cv2.CV_32F, 1, 0, ksize=5)[:, : int(W2 * 0.6)]
    hz = cv2.medianBlur(np.argmax(gx, axis=1).astype(np.float32).reshape(-1, 1), 5).ravel()
    hz = np.convolve(np.pad(hz, 60, mode="edge"), np.ones(121) / 121, mode="same")[60:-60]
    xs = np.arange(W2)[None, :]
    m = xs > hz[:, None] + 60
    rowsky = np.array([np.median(sm[i, int(hz[i]) + 300:int(hz[i]) + 900]) for i in range(H2)])
    near = xs < hz[:, None] + 750
    m &= ~near | (sm > 0.85 * rowsky[:, None])
    return cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raws", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--comet-half", nargs="*", type=float, default=[], help="X Y pairs (half px) to mask, any frame")
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--dust", action="store_true", help="multiply a small-scale dust map (off: tracked frames leak ground/comet into it)"); ap.add_argument("--bin", type=int, default=2)
    a = ap.parse_args()
    raws = sorted(a.raws); sel = [raws[i] for i in np.linspace(0, len(raws) - 1, min(a.n, len(raws))).astype(int)]
    info = raw_info(sel[0]); H, W = info["H"], info["W"]; b = a.bin
    h2, w2 = H // 2 // b, W // 2 // b
    planes = [[[] for _ in range(2)] for _ in range(2)]
    heads = np.array(a.comet_half, float).reshape(-1, 2)
    yy0, xx0 = np.mgrid[0:H // 2, 0:W // 2]
    for p in sel:
        cfa = read_cfa(p, H, W, info["black"], info["colors"])
        half = cfa.reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3))
        sky = sky_mask_half(half)
        for hx, hy in heads:
            sky &= np.hypot(xx0 - hx, yy0 - hy) > 160
        for i in range(2):
            for j in range(2):
                q = cfa[i::2, j::2].astype(np.float32)
                med = np.median(q[sky])
                v = np.where(sky, q / med, np.nan)
                v = np.nanmean(v[: h2 * b, : w2 * b].reshape(h2, b, w2, b), axis=(1, 3))
                planes[i][j].append(v.astype(np.float32))
        print(f"  {os.path.basename(p)}: sky {100 * sky.mean():.0f}% of frame", flush=True)
    flat = np.zeros((H, W), np.float32); report = {}
    yy, xx = np.mgrid[0:h2, 0:w2]
    for i in range(2):
        for j in range(2):
            m = np.nanmedian(np.stack(planes[i][j]), axis=0)
            X = (2 * b * xx + b + j - (W - 1) / 2); Y = (2 * b * yy + b + i - (H - 1) / 2)
            rn = np.hypot(X, Y) / np.hypot(W / 2, H / 2)
            ok = np.isfinite(m) & (m > 0)
            A = np.stack([rn ** 2, rn ** 4, rn ** 6, X / W, Y / H, np.ones_like(rn)], -1)
            use = ok.copy()
            for _ in range(3):                                         # robust: drop stars / comet / residual ground
                coef, *_ = np.linalg.lstsq(A[use], np.log(m[use]), rcond=None)
                r = np.log(np.where(ok, m, 1)) - A @ coef; s = 1.4826 * np.median(np.abs(r[use]))
                use = ok & (np.abs(r) < 3 * s)
            fit = A @ coef
            # dust map: small-scale residual (stars removed by a median), large scales removed
            res = np.where(ok, m / np.exp(fit), 1.0).astype(np.float32)
            res = cv2.medianBlur(res, 5)
            wgt = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 30 / b)
            large = cv2.GaussianBlur(np.where(ok, res, 0).astype(np.float32), (0, 0), 30 / b) / np.maximum(wgt, 1e-3)
            dust = np.where(ok, res / np.maximum(large, 1e-3), 1.0)
            dust = np.clip(dust, 0.7, 1.0)                              # only shadows (darker), no stars
            dust[dust > 0.985] = 1.0
            dust = cv2.GaussianBlur(dust, (0, 0), 1.0)
            Xf = (np.arange(W // 2) * 2 + j - (W - 1) / 2)[None, :]; Yf = (np.arange(H // 2) * 2 + i - (H - 1) / 2)[:, None]
            rf = np.hypot(Xf, Yf) / np.hypot(W / 2, H / 2)
            v = np.exp(coef[0] * rf ** 2 + coef[1] * rf ** 4 + coef[2] * rf ** 6)
            if a.dust: v *= cv2.resize(dust, (W // 2, H // 2), interpolation=cv2.INTER_CUBIC)
            flat[i::2, j::2] = v.astype(np.float32)
            ch = "RGGB"[2 * i + j]
            report[f"{ch}{i}{j}"] = dict(coef=[float(c) for c in coef[:3]], corner=float(np.exp(coef[0] + coef[1] + coef[2])),
                                         dust_min=float(dust.min()), dust_px=int((dust < 0.98).sum()) * b * b)
    np.save(a.out, flat)
    json.dump(dict(frames=[os.path.basename(p) for p in sel], channels=report), open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    for k, v in report.items():
        print(f"{k}: corner {100 * v['corner']:.0f}% of centre; dust: deepest {100 * v['dust_min']:.0f}%, {v['dust_px']} half-px below 98%")
    g = flat[0::2, 1::2]
    small = cv2.resize(g / g.max(), (880, int(880 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_preview.png", (np.clip(small, 0, 1) * 255).astype(np.uint8))
    d = cv2.normalize(g / cv2.GaussianBlur(g, (0, 0), 80), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_dust.png", cv2.resize(d, (880, int(880 * g.shape[0] / g.shape[1]))))


if __name__ == "__main__":
    main()
