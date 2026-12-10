# 32-bit float TIFFs of display-referred (stretched, sRGB-encoded) pictures.
# Photoshop and Preview treat a float TIFF as linear light and apply the display gamma themselves, so the file must hold
# sRGB-DECODED values; writing the stretched values directly makes the picture look grey and washed out.
#   w32(path, x): x is display-referred (what the 16-bit file and the jpg hold) -> stored decoded
#   r32(path):    returns the display-referred values again (inverse of w32)
# Files written before this helper existed hold undecoded values: read those with tifffile.imread, not r32.
# Additive layers (Linear Dodge): Photoshop adds the layers of a 32-bit document in linear light. So that base + layer gives
# the same picture there, an additive layer d over a base S is stored as  dec(clip(S + d)) - dec(S)  (w32_add).
import numpy as np, tifffile

def srgb_decode(v):
    v = np.asarray(v, np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)

def srgb_encode(v):
    v = np.asarray(v, np.float32)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055).astype(np.float32)

def w32(path, x):
    tifffile.imwrite(path, srgb_decode(x), photometric="rgb")

def r32(path):
    return srgb_encode(tifffile.imread(path))

def w32_add(path, base, d):
    """additive layer d (display-referred) over the display-referred base: decoded difference, see the header"""
    y = np.maximum(srgb_decode(np.clip(np.asarray(base, np.float32) + d, 0, 1)) - srgb_decode(np.clip(base, 0, 1)), 0)
    tifffile.imwrite(path, y.astype(np.float32), photometric="rgb"); return y
