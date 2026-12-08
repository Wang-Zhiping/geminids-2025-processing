#!/usr/bin/env python3
"""
Full-resolution float32 sky stack for a fixed tripod (Siril-like), sky and ground handled separately.

warp  : every frame -> CFA float32 -> hot-pixel fix -> synthetic flat -> white balance ->
        Malvar-He-Cutler demosaic (float32) -> camera RGB to linear sRGB ->
        own star registration (rotation to the nearest aligned keyframe, calibrated lens) ->
        Lanczos-4 resampling onto the reference canvas (sky pixels only, ground = NaN) -> .npy crop on disk
stack : per-frame additive+scale normalisation, NaN-aware winsorized sigma clipping,
        noise-weighted mean (float64 accumulation) -> float32 TIFF + frame-count map + preview

Usage:
  python sky_stack.py warp  --work W --dirs D.. --segments A:B .. --ref NKO_6883 --calib C --tmp T [--extend]
  python sky_stack.py refimage --tmp T --frames N.. --out ref_G.npy
  python sky_stack.py hotmap --dirs D.. --segments A:B .. --out hotmap.npy [--n 60]
  python sky_stack.py stack --tmp T --first A --last B --name view1 --out O [--crop-frame]
"""
import argparse, csv, glob, json, math, os, re, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one thread per worker process: no oversubscription
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import meteor_composite as mc
from landscape_stack import raw_info, read_cfa, cosmetic, XYZ_FROM_SRGB

# ------------------------------------------------------------------ demosaic (float32, Malvar 2004)
_K_G = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8
_K_ROW = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]], np.float32) / 8
_K_COL = _K_ROW.T.copy()
_K_DIAG = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8


def malvar_rggb(cfa):
    """Malvar-He-Cutler demosaic, float32, low memory (one filtered image alive at a time)."""
    H, W = cfa.shape
    out = np.empty((H, W, 3), np.float32)
    f = lambda k: cv2.filter2D(cfa, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    R, G, B = out[..., 0], out[..., 1], out[..., 2]
    R[0::2, 0::2] = cfa[0::2, 0::2]; B[1::2, 1::2] = cfa[1::2, 1::2]
    G[0::2, 1::2] = cfa[0::2, 1::2]; G[1::2, 0::2] = cfa[1::2, 0::2]
    t = f(_K_G); G[0::2, 0::2] = t[0::2, 0::2]; G[1::2, 1::2] = t[1::2, 1::2]
    t = f(_K_ROW); R[0::2, 1::2] = t[0::2, 1::2]; B[1::2, 0::2] = t[1::2, 0::2]
    t = f(_K_COL); R[1::2, 0::2] = t[1::2, 0::2]; B[0::2, 1::2] = t[0::2, 1::2]
    t = f(_K_DIAG); R[1::2, 1::2] = t[1::2, 1::2]; B[0::2, 0::2] = t[0::2, 0::2]
    return out


_CACHE = {}


def _cached(path):
    if path and path not in _CACHE:
        _CACHE[path] = np.load(path)
    return _CACHE.get(path)


def develop(path, info, hot, flat):
    """RAW -> linear sRGB float32 (H, W, 3), plus half-size luminance for star finding."""
    H, W = info["H"], info["W"]
    cfa = read_cfa(path, H, W, info["black"], info["colors"])
    half = cfa.reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3))
    if hot is not None:
        cfa, _ = cosmetic(cfa, hot)
    if flat is not None:
        cfa /= flat
    cfa /= (info["white"] - float(np.mean(info["black"])))
    wb = np.array(info["wb"], float); pat = info["pattern"]
    mult = {c: wb[k] / wb[1] for k, c in enumerate("RGBG")}
    for i in range(2):
        for j in range(2):
            cfa[i::2, j::2] *= np.float32(mult[pat[2 * i + j]])
    assert pat == "RGGB", pat
    rgb = malvar_rggb(cfa.astype(np.float32))
    cam_rgb = np.array(info["cam_xyz"]) @ XYZ_FROM_SRGB
    cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)
    M = np.linalg.inv(cam_rgb).astype(np.float32)
    r, g_, b = rgb[..., 0].copy(), rgb[..., 1].copy(), rgb[..., 2].copy()
    for c in range(3):
        rgb[..., c] = M[c, 0] * r + M[c, 1] * g_ + M[c, 2] * b
    del r, g_, b
    return rgb, half


# ------------------------------------------------------------------ residual registration
def refine_maps(G, MX, MY, ref, bx0, by0, CW, CH, tile=384, deg=5, iters=3):
    """The rotation model (star chain + lens) can leave tens of px on a wide lens far from the reference time
    (16 mm Sony: chain drift and distortion errors). Measure the remaining shift of the stars against a reference
    image on the canvas (phase correlation of star high-pass, tiles), fit a smooth polynomial field in canvas
    coordinates, and compose it into the maps, so the frame is still resampled only once."""
    hpf = lambda x: np.sqrt(np.clip(x - cv2.GaussianBlur(x, (0, 0), 5), 0, None))
    okr = np.isfinite(ref); R = hpf(np.where(okr, ref, np.nanmedian(ref)).astype(np.float32))
    win = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
    h, w = MX.shape; info = []
    for it in range(iters):
        g = cv2.remap(G, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        okg = np.isfinite(g); Gp = hpf(np.where(okg, g, np.nanmedian(g)).astype(np.float32))
        pts = []
        for y in range(0, h - tile + 1, tile // 2):
            for x in range(0, w - tile + 1, tile // 2):
                if okg[y:y + tile, x:x + tile].mean() < 0.98 or okr[y:y + tile, x:x + tile].mean() < 0.98:
                    continue
                (dx, dy), r = cv2.phaseCorrelate(R[y:y + tile, x:x + tile], Gp[y:y + tile, x:x + tile], win)
                if r > 0.03 and abs(dx) < tile / 4 and abs(dy) < tile / 4:
                    pts.append((bx0 + x + tile / 2, by0 + y + tile / 2, dx, dy))
        if len(pts) < 10:
            return MX, MY, None
        P = np.array(pts); X = P[:, 0] / CW * 2 - 1; Y = P[:, 1] / CH * 2 - 1
        terms = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
        A = np.stack([X ** i * Y ** j for i, j in terms], 1); keep = np.ones(len(P), bool)
        if len(P) < 2 * len(terms):                      # few tiles: affine only
            terms = [(0, 0), (1, 0), (0, 1)]; A = np.stack([X ** i * Y ** j for i, j in terms], 1)
        for _ in range(6):
            cx_, *_ = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None); cy_, *_ = np.linalg.lstsq(A[keep], P[keep, 3], rcond=None)
            res = np.hypot(A @ cx_ - P[:, 2], A @ cy_ - P[:, 3]); keep = res < max(3 * np.median(res[keep]), 0.7)
        info.append(dict(tiles=int(len(P)), used=int(keep.sum()), median_shift=round(float(np.median(np.hypot(P[:, 2], P[:, 3]))), 2),
                         fit_residual=round(float(np.median(res[keep])), 2)))
        st = 16                                           # smooth field: evaluate on a coarse grid, upsample
        cy0, cx0 = np.mgrid[0:h + st:st, 0:w + st:st].astype(np.float64)
        Xn = (cx0 + bx0) / CW * 2 - 1; Yn = (cy0 + by0) / CH * 2 - 1
        D = lambda c: cv2.resize(sum(c_ * Xn ** i * Yn ** j for c_, (i, j) in zip(c, terms)).astype(np.float32),
                                 (cx0.shape[1] * st, cx0.shape[0] * st), interpolation=cv2.INTER_LINEAR)[st // 2:st // 2 + h, st // 2:st // 2 + w]
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        qx, qy = gx + D(cx_), gy + D(cy_); del gx, gy          # frame(x) = ref(x - d)  ->  sample at x + d
        MX, MY = (cv2.remap(MX, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1e4),
                  cv2.remap(MY, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1e4))
        del qx, qy
    return MX, MY, info


# ------------------------------------------------------------------ warp phase
def _warp_one(job):
    (path, name, key, Rkey, key_stars, Rref, mask_path, canvas, lens, info, calib, tmp) = job
    outp = os.path.join(tmp, name + ".npy"); metap = os.path.join(tmp, name + ".json")
    if os.path.exists(metap):
        return json.load(open(metap))
    t0 = time.time()
    cv2.setNumThreads(1)
    mc.set_lens(lens["k1"], lens["k2"])
    f, cx, cy = lens["focal_px"], lens["cx"], lens["cy"]
    hot = _cached(calib.get("hot")); flat = _cached(calib.get("flat"))
    srgb, half = develop(path, info, hot, flat)
    st = mc.find_stars(half)
    Rrel, inf = mc.match_rotation(key_stars, st, f, cx, cy)
    if Rrel is None:
        meta = dict(name=name, ok=False, why=str(inf)); json.dump(meta, open(metap, "w")); return meta
    Rf = Rkey @ Rrel
    H, W = info["H"], info["W"]
    F, CX, CY = 2 * f, 2 * cx + 0.5, 2 * cy + 0.5                     # full-resolution intrinsics
    x0c, y0c, CW, CH = canvas
    # coarse map over the whole canvas
    step = 16
    gx = np.arange(0, CW + step, step, dtype=np.float64); gy = np.arange(0, CH + step, step, dtype=np.float64)
    GX, GY = np.meshgrid(gx, gy)
    v = mc.to_vec(np.column_stack([GX.ravel() + x0c, GY.ravel() + y0c]), F, CX, CY)
    u = (Rf.T @ (Rref @ v.T)).T
    front = u[:, 2] > 0.05
    p = mc.to_pix(np.where(front[:, None], u, 1), F, CX, CY)
    inside = front & (p[:, 0] > -8) & (p[:, 0] < W + 8) & (p[:, 1] > -8) & (p[:, 1] < H + 8)
    if not inside.any():
        meta = dict(name=name, ok=False, why="no overlap"); json.dump(meta, open(metap, "w")); return meta
    ins = inside.reshape(GX.shape)
    rows = np.nonzero(ins.any(1))[0]; cols = np.nonzero(ins.any(0))[0]
    bx0, bx1 = int(gx[max(cols[0] - 1, 0)]), int(min(gx[min(cols[-1] + 1, len(gx) - 1)], CW))
    by0, by1 = int(gy[max(rows[0] - 1, 0)]), int(min(gy[min(rows[-1] + 1, len(gy) - 1)], CH))
    mx = p[:, 0].reshape(GX.shape).astype(np.float32); my = p[:, 1].reshape(GX.shape).astype(np.float32)
    mx[~front.reshape(GX.shape)] = -1e4; my[~front.reshape(GX.shape)] = -1e4
    # bilinear upsampling of the (smooth) map to full resolution inside the bbox
    def lin(n0, n1, nmax):
        pos = np.arange(n0, n1, dtype=np.float64) / step
        i = np.clip(np.floor(pos).astype(int), 0, nmax - 2); fr = (pos - i).astype(np.float32)
        return i, fr
    ix, fx = lin(bx0, bx1, len(gx)); iy, fy = lin(by0, by1, len(gy))
    def up(m):
        rows_ = m[:, ix] * (1 - fx) + m[:, ix + 1] * fx                    # (ncy, bw)
        return (rows_[iy] * (1 - fy)[:, None] + rows_[iy + 1] * fy[:, None]).astype(np.float32)
    MX = up(mx); MY = up(my)
    ref_info = None
    if calib.get("refine"):                                   # residual field against a reference image (wide lenses)
        MX, MY, ref_info = refine_maps(srgb[..., 1], MX, MY, _cached(calib["refine"])[by0:by1, bx0:bx1], bx0, by0, CW, CH)
        if ref_info is None:
            meta = dict(name=name, ok=False, why="refine failed"); json.dump(meta, open(metap, "w")); return meta
    sky = cv2.imread(mask_path, 0)
    sky = cv2.resize(sky, (W, H), interpolation=cv2.INTER_NEAREST)
    sky = cv2.erode(sky, np.ones((13, 13), np.uint8))
    valid = cv2.remap(sky, MX, MY, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127
    out = np.empty((by1 - by0, bx1 - bx0, 3), np.float32)
    for c in range(3):
        out[..., c] = cv2.remap(srgb[..., c], MX, MY, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    del srgb, MX, MY
    out[~valid] = np.nan
    np.save(outp, out)
    # statistics for normalisation / weighting
    smp = out[::4, ::4][valid[::4, ::4]]
    med = np.median(smp, axis=0); mad = 1.4826 * np.median(np.abs(smp - med), axis=0)
    hh, ww_ = out.shape[:2]                                   # noise from a central sub-window
    sub = out[hh // 4: 3 * hh // 4, ww_ // 4: 3 * ww_ // 4]; vsub = valid[hh // 4: 3 * hh // 4, ww_ // 4: 3 * ww_ // 4]
    if vsub.mean() < 0.2:
        sub, vsub = out, valid
    hp = sub - cv2.GaussianBlur(np.where(vsub[..., None], sub, med), (0, 0), 2)
    hs = hp[::3, ::3][vsub[::3, ::3]]
    noise = 1.4826 * np.median(np.abs(hs - np.median(hs, axis=0)), axis=0)
    meta = dict(name=name, ok=True, bbox=[bx0, by0, bx1, by1], med=med.tolist(), mad=mad.tolist(), noise=noise.tolist(),
                stars=int(inf["n"]), rms=float(inf["rms"]), key=key, secs=round(time.time() - t0, 1), refine=ref_info)
    json.dump(meta, open(metap, "w"))
    return meta


def cmd_warp(a):
    work = a.work
    g = np.load(os.path.join(work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    lens = json.load(open(a.lens or os.path.join(work, "lens.json")))
    lens = lens.get("lens", lens)                    # a cross_R.json (lens refined on the other camera's stars) works too
    mc.set_lens(lens["k1"], lens["k2"])
    f, cx, cy, Wh, Hh = lens["focal_px"], lens["cx"], lens["cy"], int(g["W"]), int(g["H"])
    ex = json.load(open(os.path.join(work, "exif.json")))
    from statistics import mode
    e0 = a.exp if a.exp else mode(v[2] for v in ex.values())
    excl = set()
    for c in a.exclude:
        excl |= set(re.findall(r"[A-Z]{3}_?\d{4,5}", open(c, encoding="utf-8-sig").read()))
    files = sorted({f_ for d in a.dirs for f_ in glob.glob(os.path.join(d, "*")) if f_.lower().endswith((".nef", ".arw"))},
                   key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    segs = [tuple(s.split(":")) for s in a.segments]
    frames = [p for p in files if any(lo <= name(p) <= hi for lo, hi in segs) and ex[name(p)][2] == e0 and name(p) not in excl]
    if a.only:
        lo_, hi_ = a.only.split(":"); frames = [p for p in frames if lo_ <= name(p) <= hi_]
    print(f"{len(frames)} frames to warp ({sum(any(lo <= name(p) <= hi for lo, hi in segs) for p in files)} in segments, "
          f"{len(excl)} names excluded: trails / meteors / tests)")
    info = raw_info(frames[0]); H, W = info["H"], info["W"]
    F, CX, CY = 2 * f, 2 * cx + 0.5, 2 * cy + 0.5
    Rref = R[a.ref]
    # canvas
    x0c, y0c, x1c, y1c = 0.0, 0.0, float(W), float(H)
    if a.extend:
        edge = np.concatenate([np.column_stack([np.linspace(0, W, 60), np.full(60, y)]) for y in (0, H)] +
                              [np.column_stack([np.full(60, x), np.linspace(0, H, 60)]) for x in (0, W)])
        pts = []
        for n in R:
            if any(lo <= n <= hi for lo, hi in segs):
                vv = (Rref.T @ R[n] @ mc.to_vec(edge, F, CX, CY).T).T
                pts.append(mc.to_pix(vv[vv[:, 2] > 0.2], F, CX, CY))
        P = np.vstack(pts)
        x0c, y0c = np.maximum(P.min(0), [-a.max_pad * W, -a.max_pad * H]).astype(int)
        x1c, y1c = np.minimum(P.max(0), [(1 + a.max_pad) * W, (1 + a.max_pad) * H]).astype(int)
    canvas = (int(x0c), int(y0c), int(x1c - x0c), int(y1c - y0c))
    os.makedirs(a.tmp, exist_ok=True)
    json.dump(dict(canvas=canvas, frame_rect=[int(-x0c), int(-y0c), W, H], ref=a.ref, lens=lens, segments=segs),
              open(os.path.join(a.tmp, "canvas.json"), "w"), indent=1)
    print(f"canvas {canvas[2]}x{canvas[3]} (frame {W}x{H} at offset {-x0c},{-y0c})")
    stars = {}
    keyn = sorted(R)
    def key_for(n, seg):
        cand = [k for k in keyn if seg[0] <= k <= seg[1]]
        return min(cand, key=lambda k: abs(int(k[-4:]) - int(n[-4:])))
    def star_of(k):
        p1 = os.path.join(work, "cache", k + "_stars.npy")
        return np.load(p1) if os.path.exists(p1) else np.load(os.path.join(work, "cache", k + "_layer.npz"))["stars"]
    calib = dict(hot=a.hot, flat=a.flat, refine=a.refine)
    jobs = []
    for p in frames:
        n = name(p); seg = next(s for s in segs if s[0] <= n <= s[1])
        k = key_for(n, seg)
        jobs.append((p, n, k, R[k], star_of(k), Rref, os.path.join(a.masks, f"skymask_{seg[0]}_{seg[1]}.png"),
                     canvas, lens, info, calib, a.tmp))
    if a.reverse:                                   # a helper process can work from the other end (finished frames are skipped)
        jobs = jobs[::-1]
    t0 = time.time(); bad = 0
    with ProcessPoolExecutor(a.workers) as ex_:
        for i, m in enumerate(ex_.map(_warp_one, jobs)):
            bad += not m.get("ok")
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f"   {i + 1}/{len(jobs)}  {el / 60:.1f} min, ~{el / (i + 1) * (len(jobs) - i - 1) / 60:.0f} min left, failed {bad}", flush=True)


def cmd_refimage(a):
    """reference for --refine: median G of a few warped frames next to each other (their mutual shifts are < 1 px)"""
    cv = json.load(open(os.path.join(a.tmp, "canvas.json"))); _, _, CW, CH = cv["canvas"]
    st = []
    for n in a.frames:
        m = json.load(open(os.path.join(a.tmp, n + ".json"))); x0, y0, x1, y1 = m["bbox"]
        o = np.full((CH, CW), np.nan, np.float32); o[y0:y1, x0:x1] = np.load(os.path.join(a.tmp, n + ".npy"))[..., 1]; st.append(o)
    ref = np.nanmedian(np.stack(st), axis=0).astype(np.float32)
    np.save(a.out, ref); print(f"reference from {len(st)} frames -> {a.out}")


# ------------------------------------------------------------------ hot pixels
def cmd_hotmap(a):
    """sensor defect map for cameras without one (Sony): frames spread over segments of different pointings"""
    from landscape_stack import hot_map
    files = sorted({f_ for d in a.dirs for f_ in glob.glob(os.path.join(d, "*")) if f_.lower().endswith((".nef", ".arw"))},
                   key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    segs = [tuple(s.split(":")) for s in a.segments]
    pool = [p for p in files if any(lo <= name(p) <= hi for lo, hi in segs)]
    sel = [pool[i] for i in np.linspace(0, len(pool) - 1, min(a.n, len(pool))).astype(int)]
    info = raw_info(sel[0])
    hot = hot_map(sel, info["H"], info["W"], info["black"], info["colors"])
    np.save(a.out, hot)
    print(f"hot map from {len(sel)} frames: {int(hot.sum())} hot pixels ({1e6 * hot.mean():.0f} ppm) -> {a.out}")


# ------------------------------------------------------------------ stack phase
class RowReader:
    """Row ranges of a .npy read straight from the file in large bands (np.memmap and small reads are very slow
    on exFAT/fskit volumes: every small read pulls in a large chunk). Read-ahead and caching are switched off,
    the current band is kept in memory and freed when the stack has moved past it."""
    def __init__(self, path, band=30):
        import fcntl
        self.fh = open(path, "rb", buffering=0)
        try:
            fcntl.fcntl(self.fh.fileno(), 45, 0)          # F_RDAHEAD off (macOS)
            fcntl.fcntl(self.fh.fileno(), 48, 1)          # F_NOCACHE on (macOS)
        except OSError:
            pass
        ver = np.lib.format.read_magic(self.fh)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        self.shape, _, self.dtype = rd(self.fh)
        self.off = self.fh.tell(); self.row = int(np.prod(self.shape[1:])) * np.dtype(self.dtype).itemsize
        self.band = band; self.c0 = self.c1 = 0; self.cache = None
    def rows(self, r0, r1):
        if self.cache is None or r0 < self.c0 or r1 > self.c1:
            self.c0, self.c1 = r0, min(self.shape[0], max(r1, r0 + self.band))
            self.fh.seek(self.off + self.c0 * self.row)
            buf = bytearray((self.c1 - self.c0) * self.row); mv = memoryview(buf); got = 0
            while got < len(buf):
                n = self.fh.readinto(mv[got:]); got += n
                if not n: raise IOError("short read")
            self.cache = np.frombuffer(buf, self.dtype).reshape((self.c1 - self.c0,) + tuple(self.shape[1:]))
        return self.cache[r0 - self.c0:r1 - self.c0]
    def release(self):
        self.cache = None


def _poly(x, y, deg):
    return np.stack([x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def _bgfit_one(job):
    """Smooth background (light pollution / horizon glow) of one warped frame: polynomial in canvas coords,
    fitted to sigma-clipped medians of boxes of the star-removed binned frame (stars, Milky Way rejected)."""
    path, metap, CW, CH, deg = job
    m = json.load(open(metap))
    if "bgpoly" in m and m["bgpoly"]["deg"] == deg:
        return m["name"]
    cv2.setNumThreads(1)
    rr = RowReader(path, band=1 << 30); img = rr.rows(0, rr.shape[0]).astype(np.float32); rr.release()
    bx0, by0, bx1, by1 = m["bbox"]
    b = 16; h, w = img.shape[0] // b, img.shape[1] // b
    valid = ~np.isnan(img[: h * b, : w * b, 1])
    vs = valid.reshape(h, b, w, b).mean(axis=(1, 3)) > 0.999
    sm = np.nan_to_num(img[: h * b, : w * b]).reshape(h, b, w, b, 3).mean(axis=(1, 3))
    del img
    sm = np.dstack([cv2.medianBlur(sm[..., c].astype(np.float32), 5) for c in range(3)])
    yy, xx = np.mgrid[0:h, 0:w]
    X = ((bx0 + (xx + 0.5) * b) / CW * 2 - 1)[vs]; Y = ((by0 + (yy + 0.5) * b) / CH * 2 - 1)[vs]
    V = sm[vs]
    A = _poly(X, Y, deg); keep = np.ones(len(V), bool); Lv = V.mean(1)
    for _ in range(10):
        coef, *_ = np.linalg.lstsq(A[keep], Lv[keep], rcond=None)
        r = Lv - A @ coef; sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        new = (r < 2.0 * sd) & (r > -4 * sd)
        if (new == keep).all():
            break
        keep = new
    coefs = [np.linalg.lstsq(A[keep], V[keep, c], rcond=None)[0].tolist() for c in range(3)]
    level = [float(np.median((A[keep] @ np.array(c)))) for c in coefs]
    m["bgpoly"] = dict(deg=deg, coefs=coefs, level=level, used=int(keep.sum()), boxes=int(len(keep)))
    json.dump(m, open(metap, "w"))
    return m["name"]


def cmd_bgfit(a):
    cv = json.load(open(os.path.join(a.tmp, "canvas.json")))
    _, _, CW, CH = cv["canvas"]
    metas = sorted(p for p in glob.glob(os.path.join(a.tmp, "*.json")) if not p.endswith("canvas.json"))
    jobs = [(p[:-5] + ".npy", p, CW, CH, a.deg) for p in metas if json.load(open(p)).get("ok")]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex_:
        for i, _ in enumerate(ex_.map(_bgfit_one, jobs)):
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"   bgfit {i + 1}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_stack(a):
    import bottleneck as bn
    import tifffile
    cv = json.load(open(os.path.join(a.tmp, "canvas.json")))
    x0c, y0c, CW, CH = cv["canvas"]
    metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.tmp, "*.json"))) if not p.endswith("canvas.json")]
    metas = [m for m in metas if m.get("ok") and a.first <= m["name"] <= a.last]
    print(f"{a.name}: stacking {len(metas)} frames", flush=True)
    ox, oy, ow, oh = (cv["frame_rect"] if a.crop_frame else (0, 0, CW, CH))
    # normalisation (additive + scale) to the frame nearest the middle; noise weights
    ref = metas[len(metas) // 2]
    med = np.array([m["med"] for m in metas]); mad = np.array([m["mad"] for m in metas]); noi = np.array([m["noise"] for m in metas])
    scale = np.array(ref["mad"]) / mad; off = np.array(ref["med"]) - med * scale
    w = 1.0 / (noi * scale) ** 2; w /= w.mean()
    arrs = [RowReader(os.path.join(a.tmp, m["name"] + ".npy")) for m in metas]
    out = np.full((oh, ow, 3), np.nan, np.float32); cnt = np.zeros((oh, ow), np.uint16)
    blk = a.block; t0 = time.time()
    for r0 in range(0, oh, blk):
        r1 = min(oh, r0 + blk)
        ya, yb = r0 + oy, r1 + oy
        sel = [i for i, m in enumerate(metas) if m["bbox"][1] < yb and m["bbox"][3] > ya
               and m["bbox"][0] < ox + ow and m["bbox"][2] > ox]
        ss = set(sel)
        for i, r_ in enumerate(arrs):
            if r_.cache is not None and i not in ss:
                r_.release()
        if not sel:
            continue
        X = np.full((len(sel), r1 - r0, ow, 3), np.nan, np.float32)
        for k, i in enumerate(sel):
            bx0, by0, bx1, by1 = metas[i]["bbox"]
            ra, rb = max(ya, by0), min(yb, by1); ca, cb = max(ox, bx0), min(ox + ow, bx1)
            if ra >= rb or ca >= cb:
                continue
            X[k, ra - ya:rb - ya, ca - ox:cb - ox] = arrs[i].rows(ra - by0, rb - by0)[:, ca - bx0:cb - bx0]
            if a.frame_bg:                                   # remove this frame's own gradient, keep its level
                bp = metas[i]["bgpoly"]
                gx = ((np.arange(ca, cb) + 0.5) / CW * 2 - 1); gy = ((np.arange(ra, rb) + 0.5) / CH * 2 - 1)
                T = _poly(gx[None, :], gy[:, None], bp["deg"]).astype(np.float32)
                for c in range(3):
                    X[k, ra - ya:rb - ya, ca - ox:cb - ox, c] -= T @ np.float32(bp["coefs"][c]) - np.float32(bp["level"][c])
            X[k] = X[k] * scale[i] + off[i]
        c = bn.nanmedian(X, axis=0)
        s = 1.4826 * bn.nanmedian(np.abs(X - c), axis=0) + 1e-12
        for _ in range(3):
            wz = np.clip(X, c - 1.5 * s, c + 1.5 * s)
            c = bn.nanmean(wz, axis=0); s = 1.134 * bn.nanstd(wz, axis=0) + 1e-12
        keep = np.abs(X - c) <= a.k * s                     # NaN -> False
        del s
        wsel = w[sel].astype(np.float32)
        num = np.zeros(X.shape[1:], np.float64); den = np.zeros(X.shape[1:], np.float64)
        for k in range(len(sel)):                           # frame by frame: no (n, rows, W, 3) temporaries
            kk = keep[k]
            num += np.where(kk, X[k], 0.0) * wsel[k]; den += kk * wsel[k]
        del keep
        res = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        n_obs = (~np.isnan(X[..., 1])).sum(0)
        res[n_obs < a.min_frames] = np.nan
        out[r0:r1] = res.astype(np.float32); cnt[r0:r1] = n_obs
        if (r0 // blk) % 25 == 0:
            el = time.time() - t0
            print(f"   rows {r1}/{oh}  {el / 60:.1f} min, ~{el / r1 * (oh - r1) / 60:.0f} min left", flush=True)
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, a.name)
    tifffile.imwrite(base + "_sky_linear_f32.tif", out, photometric="rgb")
    tifffile.imwrite(base + "_frames_per_pixel_u16.tif", cnt)
    alpha = (~np.isnan(out[..., 1])).astype(np.float32)
    tifffile.imwrite(base + "_sky_rgba_f32.tif", np.dstack([np.nan_to_num(out, nan=0.0), alpha]).astype(np.float32),
                     photometric="rgb", extrasamples=["unassalpha"])
    # preview
    v = out[alpha > 0]
    lo = np.nanpercentile(v, 5, axis=0)                      # per-channel background (neutral sky)
    span = float(np.max(np.nanpercentile(v, 99.8, axis=0) - lo))  # one scale for all channels: star colours kept
    d = np.arcsinh(np.clip((out - lo) / span, 0, None) * 30) / np.arcsinh(30)
    im = (np.nan_to_num(np.clip(d, 0, 1)) * 255).astype(np.uint8)[..., ::-1]
    s_ = 2000 / im.shape[1]
    cv2.imwrite(base + "_preview.jpg", cv2.resize(im, (2000, int(im.shape[0] * s_)), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(dict(frames=[m["name"] for m in metas], weights=w.round(3).tolist(), median_frames_per_pixel=float(np.median(cnt[cnt > 0])),
                   minutes=round((time.time() - t0) / 60, 1)), open(base + "_info.json", "w"), indent=1)
    print(f"   done -> {base}_*.tif  (median {np.median(cnt[cnt > 0]):.0f} frames per pixel)")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("warp")
    w.add_argument("--work", required=True); w.add_argument("--dirs", nargs="+", required=True)
    w.add_argument("--segments", nargs="+", required=True); w.add_argument("--ref", required=True)
    w.add_argument("--masks", required=True); w.add_argument("--tmp", required=True)
    w.add_argument("--reverse", action="store_true")
    w.add_argument("--lens"); w.add_argument("--hot"); w.add_argument("--flat")
    w.add_argument("--exclude", nargs="*", default=[]); w.add_argument("--extend", action="store_true")
    w.add_argument("--refine", default=None, help="reference G image on the canvas (.npy, NaN = none): measure and "
                   "remove the residual shift field of every frame (wide lenses whose chain / lens model is not exact)")
    w.add_argument("--exp", type=float, default=None, help="exposure (s) of the frames to use (default: most common)")
    w.add_argument("--max-pad", type=float, default=0.6); w.add_argument("--only", default=None); w.add_argument("--workers", type=int, default=3)
    s = sp.add_parser("stack")
    s.add_argument("--tmp", required=True); s.add_argument("--first", required=True); s.add_argument("--last", required=True)
    s.add_argument("--name", required=True); s.add_argument("--out", required=True)
    s.add_argument("--crop-frame", action="store_true"); s.add_argument("--k", type=float, default=3.0)
    s.add_argument("--block", type=int, default=6); s.add_argument("--min-frames", type=int, default=3)
    s.add_argument("--frame-bg", action="store_true", help="subtract each frame's own fitted gradient (needs bgfit)")
    b = sp.add_parser("bgfit")
    b.add_argument("--tmp", required=True); b.add_argument("--deg", type=int, default=2)
    b.add_argument("--workers", type=int, default=2)
    rf = sp.add_parser("refimage")
    rf.add_argument("--tmp", required=True); rf.add_argument("--frames", nargs="+", required=True); rf.add_argument("--out", required=True)
    hm = sp.add_parser("hotmap")
    hm.add_argument("--dirs", nargs="+", required=True); hm.add_argument("--segments", nargs="+", required=True)
    hm.add_argument("--out", required=True); hm.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    {"warp": cmd_warp, "stack": cmd_stack, "bgfit": cmd_bgfit, "hotmap": cmd_hotmap, "refimage": cmd_refimage}[a.cmd](a)


if __name__ == "__main__":
    main()
