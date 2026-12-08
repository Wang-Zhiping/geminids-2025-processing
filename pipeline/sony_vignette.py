#!/usr/bin/env python3
"""
Vignetting of the src camera (Sony, no flat field) and its per-setting scale to the canvas camera, from the
per-star flux ratios of several frames (sony_flux_match.py):

    ratio(frame, rho bin, c) = sum F_dst / sum F_src  (ratio of sums over the stars in the bin: the src noise
                                                       averages out instead of skewing the ratio)
    log ratio = log s(frame, c) + a_c rho^2 + b_c rho^4      i.e. V_c(rho) = exp(-(a_c rho^2 + b_c rho^4))

(rho = distance from the src frame centre / half diagonal; linear weighted least squares). Per-frame
constants absorb the atmosphere at that time; the scale of a setting (ISO, exposure) is the median of its
frames. A meteor piece seen at radius rho in a frame of setting k gets  scale_k / V_L(rho)  (V_L from the
summed channels, one curve for all colours: the per-channel curves are too loose at large rho and would
tint the meteors; colour comes from the per-setting scale only).

Usage:  python sony_vignette.py --flux FLUX_DIR/*.json --exif sony_exif.csv --out vignette.json
"""
import argparse, csv, json, os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flux", nargs="+", required=True); ap.add_argument("--exif", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    iso = {os.path.splitext(os.path.basename(r["file"]))[0]: (r["iso"], r["exp"]) for r in csv.DictReader(open(a.exif))}
    fr = [json.load(open(p)) for p in a.flux]
    names = [f["src_frame"] for f in fr]
    out = dict(frames={}, settings={}, vignette={})
    nf = len(fr)
    for c, ch in enumerate("RGBL"):                 # L = R+G+B: one curve for all channels (the one used)
        rows, y, w = [], [], []
        for i, f in enumerate(fr):
            q = np.array(f["per_star"]["rho"])
            sel = slice(None) if ch == "L" else c
            fd = np.atleast_2d(np.array(f["per_star"]["flux_dst_per_s"]).T)[sel].T
            fs = np.atleast_2d(np.array(f["per_star"]["flux_src_per_s"]).T)[sel].T
            fd, fs = (fd.sum(1), fs.sum(1)) if ch == "L" else (fd, fs)
            for lo in np.arange(0, 1.0, 0.1):
                m = (q >= lo) & (q < lo + 0.1)
                if m.sum() < 8 or fs[m].sum() <= 0:
                    continue
                e = np.zeros(nf + 2); e[i] = 1; qm = float(np.average(q[m], weights=fd[m]))
                e[nf], e[nf + 1] = qm ** 2, qm ** 4
                rows.append(e); y.append(np.log(fd[m].sum() / fs[m].sum())); w.append(np.sqrt(m.sum()))
        A, y, w = np.array(rows), np.array(y), np.array(w)
        x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        resid = y - A @ x
        a_, b_ = x[nf], x[nf + 1]
        out["vignette"][ch] = dict(a=float(a_), b=float(b_), bins=len(y), rms_log=float(np.sqrt(np.mean(resid ** 2))),
                                   V_at={f"{q:.1f}": float(np.exp(-(a_ * q * q + b_ * q ** 4))) for q in (0.2, 0.4, 0.6, 0.8)})
        if ch == "L":
            continue
        for i, n in enumerate(names):
            out["frames"].setdefault(n, dict(setting="ISO%s_%ss" % iso[n], scale_rgb=[0, 0, 0]))
            out["frames"][n]["scale_rgb"][c] = float(np.exp(x[i]))
    for n, f in out["frames"].items():
        out["settings"].setdefault(f["setting"], []).append(f["scale_rgb"])
    out["settings"] = {k: dict(scale_rgb=np.median(np.array(v), 0).tolist(),
                               spread_rgb=(np.std(np.log(np.array(v)), 0)).tolist(), n=len(v))
                       for k, v in out["settings"].items()}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["vignette"], indent=1)); print(json.dumps(out["settings"], indent=1))
    for n, f in out["frames"].items():
        print(n, f["setting"], np.round(f["scale_rgb"], 3))


if __name__ == "__main__":
    main()
