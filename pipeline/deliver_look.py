#!/usr/bin/env python3
"""
Write a stretched (LOOK) float image in the delivery formats of output/ (see BASELINE.md "Delivery format"):

  NAME.jpg               full size, q95
  NAME_16bit_PS版.tif     uint16, clipped to [0,1], embedded sRGB ICC (looks like the JPG everywhere)
  NAME_32bit完整版.tif     float32, sRGB-decoded (linear light) LOOK values, > 1 kept (Photoshop / Preview
                         gamma-encode float TIFF on display, so this shows the same look)

Usage:  python deliver_look.py --look X_LOOK_f32.tif --out DIR/NAME [--no-tif]
"""
import argparse

import cv2
import numpy as np
import tifffile


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-tif", action="store_true", help="preview: JPG only")
    a = ap.parse_args()
    x = np.nan_to_num(tifffile.imread(a.look).astype(np.float32))
    cv2.imwrite(a.out + ".jpg", (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if a.no_tif:
        return
    from PIL import ImageCms
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tifffile.imwrite(a.out + "_16bit_PS版.tif", (np.clip(x, 0, 1) * 65535 + 0.5).astype(np.uint16), photometric="rgb",
                     extratags=[(34675, "B", len(icc), icc, True)])
    tifffile.imwrite(a.out + "_32bit完整版.tif", srgb_decode(x), photometric="rgb")


if __name__ == "__main__":
    main()
