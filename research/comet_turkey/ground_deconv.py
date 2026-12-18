#!/usr/bin/env python3
"""
Deconvolve the ground stack of a tracked sequence. The mount follows the stars, so the ground slides during each
exposure: a short straight motion blur whose direction and length follow from the ground transforms of the frames
(geometry_p_stacked.json: position of a ground point against time). The stack mixes exposures of different length,
so the kernel is the mix of the line lengths, weighted by the number of frames of each, convolved with a small
Gaussian (optics, demosaicing, registration). Richardson-Lucy on the linear data, damped.

Usage: ground_deconv.py WORK TAG --iters 10 20 [--sigma 0.9]
Writes WORK/TAG/TAG_ground_p_rl{N}_linear32.tif (new files; never overwrites).
"""
import argparse, json, os, sys, datetime as dt
import numpy as np, cv2, tifffile

cv2.setNumThreads(4)


def motion_kernel(geo_frames, sigma):
    fr = [f for f in geo_frames if f.get("M_ground_full") is not None and np.array(f["M_ground_full"]).shape == (2, 3)]
    T = np.array([dt.datetime.fromisoformat(f["t"]).timestamp() for f in fr]); E = np.array([f["exp"] for f in fr])
    Ms = [np.vstack([np.array(f["M_ground_full"]), [0, 0, 1]]) for f in fr]
    vs = []
    for x, y in [(300, 800), (1200, 2300), (600, 4000), (1700, 3500)]:
        pos = np.array([np.linalg.solve(M, np.array([x, y, 1.0]))[:2] for M in Ms])
        vs.append(np.polyfit(T - T[0], pos, 1)[0])
    v = np.mean(vs, 0)                                                     # px / s, sensor orientation
    S = 31; c = S // 2; k = np.zeros((S, S), np.float64)
    exps, counts = np.unique(E, return_counts=True)
    for e, n in zip(exps, counts):
        L = v * e; steps = max(int(np.ceil(np.hypot(*L) * 4)), 1)
        line = np.zeros((S, S))
        for t in np.linspace(-0.5, 0.5, steps):                              # sub-pixel line, bilinear
            px, py = c + t * L[0], c + t * L[1]; x0, y0 = int(np.floor(px)), int(np.floor(py)); fx, fy = px - x0, py - y0
            line[y0, x0] += (1 - fx) * (1 - fy); line[y0, x0 + 1] += fx * (1 - fy); line[y0 + 1, x0] += (1 - fx) * fy; line[y0 + 1, x0 + 1] += fx * fy
        k += n * line / line.sum()
    k = cv2.GaussianBlur(k, (0, 0), sigma); k /= k.sum()
    info = f"ground motion {np.hypot(*v):.3f} px/s at {np.degrees(np.arctan2(v[1], v[0])):.0f} deg; exposures " + \
           ", ".join(f"{n} x {e:g} s ({np.hypot(*v) * e:.1f} px)" for e, n in zip(exps, counts)) + f"; optics sigma {sigma}"
    return k.astype(np.float32), info


def rl(img, k, iters):
    kf = k[::-1, ::-1].copy(); est = img.copy()
    for _ in range(iters):
        conv = cv2.filter2D(est, -1, k, borderType=cv2.BORDER_REFLECT)
        rel = img / np.maximum(conv, 1e-6)
        est = est * cv2.filter2D(rel, -1, kf, borderType=cv2.BORDER_REFLECT)
        est = np.clip(est, 0, 4 * img.max())
    return est


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("tag")
    ap.add_argument("--iters", nargs="+", type=int, default=[10, 20]); ap.add_argument("--sigma", type=float, default=0.9)
    a = ap.parse_args(); wd = os.path.join(a.work, a.tag)
    geo = json.load(open(os.path.join(wd, "geometry_p_stacked.json")))
    k, info = motion_kernel(geo["frames"], a.sigma); print(info)
    g = np.nan_to_num(tifffile.imread(os.path.join(wd, f"{a.tag}_ground_p_linear32.tif")).astype(np.float32))
    off = np.float32(max(0.0, -float(g.min())) + 1e-3)                    # RL needs positive data
    for n in a.iters:
        out = os.path.join(wd, f"{a.tag}_ground_p_rl{n}_linear32.tif")
        if os.path.exists(out): sys.exit(f"{out} exists: never overwrite")
        d = np.dstack([rl(g[..., c] + off, k, n) - off for c in range(3)]).astype(np.float32)
        hp0 = g[..., 1] - cv2.GaussianBlur(g[..., 1], (0, 0), 3); hp1 = d[..., 1] - cv2.GaussianBlur(d[..., 1], (0, 0), 3)
        print(f"  RL {n} iterations: small-scale contrast x{hp1.std() / hp0.std():.2f}; written {out}")
        tifffile.imwrite(out, d, compression="zlib")


if __name__ == "__main__":
    main()
