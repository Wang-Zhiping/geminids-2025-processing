#!/usr/bin/env python3
"""Review tiles at 100 % (and 200 % for the tree crown) along the ground edge: TILES.jpg with labels; the same
positions for every round so rounds can be compared. Usage: matte_tiles.py REVIEW.jpg ALPHA.npy OUT.jpg [OLD.jpg]"""
import sys, numpy as np, cv2
im = cv2.imread(sys.argv[1]); al = np.load(sys.argv[2]).astype(np.float32); H, W = al.shape
old = cv2.imread(sys.argv[4]) if len(sys.argv) > 4 else None
top = np.where((al > 0.5).any(0), (al > 0.5).argmax(0), H)            # first ground row per column
pos = []
for x in np.linspace(150, W - 150, 9).astype(int): pos.append((int(top[x]), int(x), 1))  # ridge, 9 places
# tree crown: columns where the ground rises highest
tc = int(np.argmin(cv2.blur(top.astype(np.float32).reshape(1, -1), (151, 1)).ravel())); ty = int(top[tc])
for dy, dx in ((60, -330), (60, 330), (300, -420), (300, 420), (600, -480), (600, 480)): 
    x = tc + dx; pos.append((int(top[max(0, min(W - 1, x))]) if dy == 60 else ty + dy, int(x), 2))
tiles = []
for k, (y, x, z) in enumerate(pos):
    hh, ww = (220, 330) if z == 1 else (110, 165)
    y0 = int(np.clip(y - hh // 2, 0, H - hh)); x0 = int(np.clip(x - ww // 2, 0, W - ww))
    t = im[y0:y0 + hh, x0:x0 + ww]
    if old is not None: t = np.hstack([old[y0:y0 + hh, x0:x0 + ww], np.full((hh, 3, 3), 255, np.uint8), t])
    t = cv2.resize(t, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST if z > 1 else cv2.INTER_AREA)
    t = cv2.resize(t, (t.shape[1] * 440 // t.shape[0], 440)) if t.shape[0] != 440 else t
    cv2.putText(t, f"T{k + 1} x{x} y{y} {z * 100}%", (6, 22), 0, 0.6, (0, 255, 255), 2); tiles.append(t)
wmax = max(t.shape[1] for t in tiles); tiles = [np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0))) for t in tiles]
rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
cv2.imwrite(sys.argv[3], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("tiles", len(tiles), "tree crown at x", tc, "y", ty)
