"""1.2 sky: flatten the remaining large-scale background (skyglow near the horizon, colour blotches) of a stretched
(LOOK) sky, keeping the Milky Way and nebulae, then a stronger star reduction.
Background model (like DBE, automatic): stars removed by a median filter, image cut into boxes, box medians;
boxes on the Milky Way / nebulae are rejected iteratively (they stick out above a smooth surface), the surface is
a heavily smoothed interpolation of the kept boxes (normalised convolution), per channel.
result = image - surface + one neutral target level."""
import sys, numpy as np, cv2, tifffile
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pipeline"))

def background(img, valid, box=96, sigma_boxes=5.0, iters=8, k=1.2):
    H, W, _ = img.shape
    q = 4; sm = cv2.resize(np.nan_to_num(img), (W // q, H // q), interpolation=cv2.INTER_AREA)
    vm = cv2.resize(valid.astype(np.float32), (W // q, H // q), interpolation=cv2.INTER_AREA) > 0.999
    st = np.dstack([cv2.medianBlur(np.ascontiguousarray(sm[..., c]), 5) for c in range(3)])   # stars out
    b = box // q; gh, gw = sm.shape[0] // b, sm.shape[1] // b
    V = np.full((gh, gw, 3), np.nan, np.float32)
    for i in range(gh):
        for j in range(gw):
            m = vm[i*b:(i+1)*b, j*b:(j+1)*b]
            if m.mean() > 0.6: V[i, j] = np.median(st[i*b:(i+1)*b, j*b:(j+1)*b][m], axis=0)
    keep = ~np.isnan(V[..., 0]); L = np.nan_to_num(V).mean(2)
    def surf(keep):
        w = keep.astype(np.float32); out = np.zeros_like(V)
        for c in range(3):
            num = cv2.GaussianBlur(np.where(keep, V[..., c], 0).astype(np.float32), (0, 0), sigma_boxes, borderType=cv2.BORDER_REFLECT)
            den = cv2.GaussianBlur(w, (0, 0), sigma_boxes, borderType=cv2.BORDER_REFLECT)
            out[..., c] = num / np.maximum(den, 1e-4)
        return out
    for _ in range(iters):                              # reject boxes above the surface (Milky Way, nebulae)
        S = surf(keep); r = L - S.mean(2); s = 1.4826 * np.median(np.abs(r[keep]))
        keep = keep & (r < k * s)
    S = surf(keep)
    print(f"background boxes kept {keep.sum()}/{(~np.isnan(V[...,0])).sum()}")
    return cv2.resize(S, (W, H), interpolation=cv2.INTER_CUBIC), keep

if __name__ == "__main__":
    src, out_prefix = sys.argv[1], sys.argv[2]
    shrink, dim = int(sys.argv[3]), float(sys.argv[4])
    img = tifffile.imread(src)[..., :3].astype(np.float32)
    valid = ~np.isnan(img).any(2) & (np.nan_to_num(img).sum(2) > 0)
    S, keep = background(img, valid)
    target = np.full(3, float(np.median(S[valid])), np.float32) * 0.9      # neutral, slightly darker than before
    flat = np.where(valid[..., None], img - S + target, np.nan).astype(np.float32)
    # large-scale colour cast (orange skyglow near the horizon, green/blue edges): remove the smooth chroma of the
    # star-free background; H-alpha nebulae are masked out (H-alpha layer) so their red stays
    if len(sys.argv) > 5:
        ha = np.nan_to_num(tifffile.imread(sys.argv[5]).astype(np.float32)); ha = ha if ha.ndim == 2 else ha.max(2)
        q = 4; H, W = valid.shape; sm = cv2.resize(np.nan_to_num(flat), (W // q, H // q), interpolation=cv2.INTER_AREA)
        st = np.dstack([cv2.medianBlur(cv2.medianBlur(np.ascontiguousarray(sm[..., c]), 5), 5) for c in range(3)])
        hq = cv2.resize(ha, (W // q, H // q), interpolation=cv2.INTER_AREA)
        neb = cv2.GaussianBlur(hq, (0, 0), 6) > np.percentile(hq[hq > 0], 70) if (hq > 0).any() else np.zeros_like(hq, bool)
        vq = cv2.resize(valid.astype(np.float32), (W // q, H // q)) > 0.99
        w = (vq & ~neb).astype(np.float32); chroma = st - st.mean(2, keepdims=True); sig = 70
        den = cv2.GaussianBlur(w, (0, 0), sig)
        cc = np.dstack([cv2.GaussianBlur(chroma[..., c] * w, (0, 0), sig) / np.maximum(den, 1e-4) for c in range(3)])
        cc -= np.median(cc[vq], axis=0)                       # keep the overall (neutral) balance
        flat = np.where(valid[..., None], flat - cv2.resize(cc, (W, H), interpolation=cv2.INTER_CUBIC), np.nan)
        print("colour cast removed, max", np.round(np.abs(cc).max(axis=(0, 1)), 4))
    from star_reduce import reduce_stars
    a = reduce_stars(np.nan_to_num(flat), shrink=shrink, dim=dim, k=5.0)     # one pass, only real stars (k = 5 sigma)
    # star colour: stars were over-saturated blue -> keep 60 % of their chroma (background / nebulae untouched)
    bg = np.dstack([cv2.medianBlur(cv2.medianBlur(np.ascontiguousarray(a[..., c]), 5), 5) for c in range(3)])
    St = a - bg; Lm = St.mean(2, keepdims=True)
    a = bg + Lm + 0.6 * (St - Lm)
    a[~valid] = np.nan
    tifffile.imwrite(out_prefix + "_LOOK_f32.tif", a.astype(np.float32), photometric="rgb")
    np.save(out_prefix + "_bgkeep.npy", keep)
    print("wrote", out_prefix + "_LOOK_f32.tif")
