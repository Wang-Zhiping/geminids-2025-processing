#!/usr/bin/env python3
"""
Quick look at a sky-background option: star-aligned average of the aligned keyframes in one or more
segments, rendered in the reference frame's pixel grid (optionally extended beyond the frame,
"max framing"), with all star-aligned meteors screened on top. Ground of the reference frame is shown
unaligned below the skyline.

PREVIEW ONLY (half-size decode, bilinear resampling, few frames). Accumulation is float64.

Usage:
  python sky_mosaic_preview.py --work WORKDIR --dirs D1 D2 .. --segments NKO_6758:NKO_7005 [...] \
      --ref NKO_6883 --name opt1 [--extend]
"""
import argparse, glob, json, os

import cv2
import numpy as np

from meteor_composite import decode, to_vec, to_pix
from sky_background_preview import sky_mask_from_motion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--segments", nargs="+", required=True, help="FIRST:LAST per segment")
    ap.add_argument("--ref", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--extend", action="store_true", help="grow the canvas to all sky seen by the frames")
    ap.add_argument("--max-pad", type=float, default=0.6)
    ap.add_argument("--width", type=int, default=1800, help="width of the preview jpg")
    a = ap.parse_args()

    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*.NEF"))}, key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    path = {name(p): p for p in files}
    ex = json.load(open(os.path.join(a.work, "exif.json")))
    g = np.load(os.path.join(a.work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    f, cx, cy, W, H = float(g["f"]), float(g["cx"]), float(g["cy"]), int(g["W"]), int(g["H"])
    meteors = [str(x) for x in g["meteors"]]
    from statistics import mode
    e0 = mode(v[2] for v in ex.values())

    segs = [tuple(s.split(":")) for s in a.segments]
    masks, bg = {}, []
    for lo, hi in segs:
        seg_paths = [p for p in files if lo <= name(p) <= hi and ex[name(p)][2] == e0]
        masks[(lo, hi)] = sky_mask_from_motion(seg_paths, (H, W), n=40)[0]
        bg += [(n, (lo, hi)) for n in sorted(R) if lo <= n <= hi and n not in meteors]
    ref_seg = next(s for s in segs if s[0] <= a.ref <= s[1])
    Rref = R[a.ref]

    # canvas bounds in reference pixel coordinates
    x0, y0, x1, y1 = 0.0, 0.0, float(W), float(H)
    if a.extend:
        edge = np.concatenate([np.column_stack([np.linspace(0, W, 40), np.full(40, y)]) for y in (0, H)] +
                              [np.column_stack([np.full(40, x), np.linspace(0, H, 40)]) for x in (0, W)])
        pts = []
        for n, _ in bg:
            v = (Rref.T @ R[n] @ to_vec(edge, f, cx, cy).T).T
            pts.append(to_pix(v[v[:, 2] > 0.2], f, cx, cy))
        P = np.vstack(pts)
        x0, y0 = np.maximum(P.min(0), [-a.max_pad * W, -a.max_pad * H])
        x1, y1 = np.minimum(P.max(0), [(1 + a.max_pad) * W, (1 + a.max_pad) * H])
        y1 = max(y1, H)
    CW, CH = int(x1 - x0), int(y1 - y0)
    print(f"{a.name}: {len(bg)} background frames, canvas {CW}x{CH} (frame {W}x{H})")
    gx, gy = np.meshgrid(np.arange(CW) + x0, np.arange(CH) + y0)
    s_dirs = (Rref @ to_vec(np.column_stack([gx.ravel(), gy.ravel()]), f, cx, cy).T).T

    acc = np.zeros((CH, CW, 3), np.float64); wsum = np.zeros((CH, CW), np.float64)
    for i, (n, sg) in enumerate(bg):
        rgb = decode(path[n])
        sky = masks[sg]
        for c in range(3):                                   # additive normalisation on the sky
            rgb[..., c] -= np.median(rgb[..., c][sky])
        v = (R[n].T @ s_dirs.T).T
        uv = to_pix(np.where(v[:, 2:3] > 0, v, 1), f, cx, cy)
        mx = np.where(v[:, 2] > 0, uv[:, 0], -1).reshape(CH, CW).astype(np.float32)
        my = np.where(v[:, 2] > 0, uv[:, 1], -1).reshape(CH, CW).astype(np.float32)
        img = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.remap(sky.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        acc += img * m[..., None]; wsum += m
        print(f"   {i + 1}/{len(bg)} {n}", flush=True)
    skyimg = acc / np.maximum(wsum, 1)[..., None]
    covered = wsum > 0

    # reference ground (unaligned, fixed tripod) inside the frame
    ref_rgb = decode(path[a.ref])
    ground = ~masks[ref_seg]
    for c in range(3):
        ref_rgb[..., c] -= np.median(ref_rgb[..., c][masks[ref_seg]])
    gxi, gyi = int(-x0), int(-y0)
    canvas = skyimg.copy()
    gmask = np.zeros((CH, CW), bool); gmask[gyi:gyi + H, gxi:gxi + W] = ground
    canvas[gyi:gyi + H, gxi:gxi + W][ground] = ref_rgb[ground]

    # meteors
    met = np.zeros((CH, CW, 3), np.float32)
    for n in meteors:
        L = np.load(os.path.join(a.work, "cache", n + "_layer.npz"))
        crop, off = L["crop"], L["off"].astype(float)
        if not crop.size:
            continue
        h, w = crop.shape[:2]
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) + off
        vc = (Rref.T @ R[n] @ to_vec(corners, f, cx, cy).T).T
        if (vc[:, 2] <= 0).any():
            continue
        pc = to_pix(vc, f, cx, cy) - [x0, y0]
        bx0, by0 = np.maximum(np.floor(pc.min(0)).astype(int) - 2, 0)
        bx1, by1 = np.minimum(np.ceil(pc.max(0)).astype(int) + 2, [CW, CH])
        if bx1 <= bx0 or by1 <= by0:
            continue
        yy, xx = np.mgrid[by0:by1, bx0:bx1]
        v = (R[n].T @ Rref @ to_vec(np.column_stack([xx.ravel() + x0, yy.ravel() + y0]), f, cx, cy).T).T
        uv = to_pix(v, f, cx, cy) - off
        o = cv2.remap(crop, uv[:, 0].reshape(xx.shape).astype(np.float32), uv[:, 1].reshape(xx.shape).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        np.maximum(met[by0:by1, bx0:bx1], np.clip(o, 0, None), out=met[by0:by1, bx0:bx1])
    met *= (covered & ~gmask)[..., None]

    # display (neutral sky, asinh)
    sky_px = covered & ~gmask
    disp = np.zeros_like(canvas)
    for c in range(3):
        ch = canvas[..., c]; mad = np.median(np.abs(ch[sky_px] - np.median(ch[sky_px]))) + 1e-9
        disp[..., c] = ch / mad
    disp = np.arcsinh(np.clip(disp + 3, 0, None) / 3) / np.arcsinh(80 / 3)
    Lm = met.mean(2); hv = np.percentile(Lm[Lm > 0.05 * Lm.max()], 80) if (Lm > 0).any() else 1
    md = np.arcsinh(met / hv * 25) / np.arcsinh(25)
    comp = 1 - (1 - np.clip(disp, 0, 1)) * (1 - np.clip(md, 0, 1))
    comp[~(covered | gmask)] = 0
    img = (np.clip(comp, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    cv2.rectangle(img, (gxi, gyi), (gxi + W, gyi + H), (90, 90, 90), 2)
    out = os.path.join(a.work, "previews"); os.makedirs(out, exist_ok=True)
    s = a.width / img.shape[1]
    small = cv2.resize(img, (a.width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, f"{a.name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(out, f"{a.name}_full.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("frames per pixel: median %.0f, max %.0f" % (np.median(wsum[covered]), wsum.max()))


if __name__ == "__main__":
    main()
