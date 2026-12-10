# Shared by sony_meteor_brightness_variants.py (same code inline there) and nikon_meteors_curve.py
import numpy as np, cv2
def tidy(L, colsrc, min_len=45):
    """one meteor (L = luminance, peak about 1; colsrc = RGB to take the colour from): thin core along the trail axis only,
    nothing below 5 % of the peak, no pixel-scale colour fringes.  None if it is not a trail."""
    Lb = cv2.GaussianBlur(L, (0, 0), 1.0); m = Lb > 0.12 * Lb.max(); ys, xs = np.nonzero(m)
    if len(ys) < 30: return None
    wts = Lb[ys, xs]; c = np.array([np.average(xs, weights=wts), np.average(ys, weights=wts)])
    P = np.stack([xs - c[0], ys - c[1]], 1); ev, evec = np.linalg.eigh((P * wts[:, None]).T @ P / wts.sum()); v = evec[:, 1]
    along = P @ v; length = float(np.percentile(along, 99) - np.percentile(along, 1)); width = 2.355 * float(np.sqrt(max(ev[0], 1e-6)))
    if length < min_len or length < 6 * width: return None
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]; d = np.abs((xx - c[0]) * (-v[1]) + (yy - c[1]) * v[0])
    sig = float(np.clip(1.6 * np.sqrt(max(ev[0], 1e-6)), 1.6, 3.2)); core = np.exp(-(d / (1.8 * sig)) ** 4)
    soft = np.clip((Lb - 0.05) / 0.10, 0, 1); soft = soft * soft * (3 - 2 * soft)
    col = cv2.GaussianBlur(colsrc, (0, 0), 3.0); col = col / np.maximum(col.mean(2, keepdims=True), 1e-6); col = 1 + (col - 1) * 0.8
    return np.clip(L * core * soft, 0, None)[..., None] * col
def glow_even(gl):
    """four radii with falling weights: one continuous, even fall-off"""
    g = sum(w * cv2.GaussianBlur(gl, (0, 0), s) for w, s in ((0.40, 2.0), (0.30, 5.0), (0.20, 12.0), (0.10, 28.0)))
    return np.clip(g * 1.6, 0, 1) ** (1 / 1.5) * 0.42
