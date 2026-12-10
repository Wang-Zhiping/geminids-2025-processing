# 100% crops along the whole skyline (sky/mountain edge), tiled, to look for light rims
import sys, numpy as np, cv2
IN, OUT = sys.argv[1], sys.argv[2]; GAIN = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
im = cv2.imread(IN + ".jpg"); a = np.load(IN + "_L_alpha.npy"); H, W = a.shape
ridge = np.where((a > 0.5).any(0), np.argmax(a > 0.5, 0), H - 1)
tiles = []; tw, th = 750, 420
for x0 in range(0, W - tw + 1, tw):
    yc = int(np.median(ridge[x0:x0 + tw])); y0 = int(np.clip(yc - th // 2, 0, H - th))
    t = im[y0:y0 + th, x0:x0 + tw].astype(np.float32) * GAIN; t = np.clip(t, 0, 255).astype(np.uint8)
    cv2.putText(t, f"x{x0} y{y0}", (8, 22), 0, 0.6, (0, 255, 255), 1); tiles.append(t)
rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
for i, r in enumerate(rows): cv2.imwrite(f"{OUT}_{i}.jpg", r, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(len(rows))
