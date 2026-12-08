#!/usr/bin/env python3
"""
Add the Sony meteors (pieces from meteor_layer.py extract --cross) to the Nikon meteor layer of a view, in
Nikon units, with the same colour treatment as the Nikon meteors:

  piece x scale_setting / V(rho)        Sony -> Nikon camera units (sony_vignette.py; rho = where the meteor
                                        is in its Sony frame, so the vignetting of the Sony lens is undone)
        x star-colour gains of the sky  (as meteor_layer.py compose --gains)
        -> clean_piece -> recolor_measured   (as compose --clean --variants, colourfix layer)
        x extra gains of the star de-blue    (as the final Nikon layer)

Meteors seen by both cameras at the same time and place are kept once (the Nikon one is sharper). The two
camera clocks differ (--clock-offset = Nikon time - Sony time). Those pairs also calibrate the meteors
directly: the star calibration is right for starlight, but a meteor's line spectrum falls differently into the
two cameras' colour filters, so the median Nikon/Sony flux ratio of the paired meteors (per channel) is a final
correction applied to every Sony meteor (--pair-calibrate).

Usage:
  python sony_meteor_merge.py --nikon-layer NIKON_METEORS_linear_f32.tif --rect x y w h
      --groups SONY_WORK:PIECES_DIR [...] --vignette vignette.json --exif sony_exif.csv
      --nikon-info view_meteors_info.json --nikon-pieces DIR --nikon-exif exif.json
      --gains star_color.json --extra-gains extra_gains.json --out OUT_linear_f32.tif [--sony-only OUT2]
"""
import argparse, csv, json, os
from datetime import datetime, timedelta

import numpy as np
import tifffile

from meteor_layer import clean_piece, recolor_measured


def V(vig, rho):
    """luminance vignetting (same for all channels); rho capped at the largest radius with star data"""
    rho = min(rho, 0.7)
    return np.float32(np.exp(-(vig["L"]["a"] * rho ** 2 + vig["L"]["b"] * rho ** 4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nikon-layer", required=True); ap.add_argument("--rect", nargs=4, type=int, required=True)
    ap.add_argument("--groups", nargs="+", required=True, help="SONY_WORK:PIECES_DIR")
    ap.add_argument("--vignette", required=True); ap.add_argument("--exif", required=True)
    ap.add_argument("--nikon-info", required=True); ap.add_argument("--nikon-pieces", required=True)
    ap.add_argument("--nikon-exif", required=True)
    ap.add_argument("--gains", required=True); ap.add_argument("--extra-gains", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--sony-only")
    ap.add_argument("--dup-seconds", type=float, default=30); ap.add_argument("--dup-px", type=float, default=300)
    ap.add_argument("--clock-offset", type=float, default=0.0, help="Nikon EXIF time - Sony EXIF time (s)")
    ap.add_argument("--pair-calibrate", action="store_true")
    ap.add_argument("--drop", nargs="*", default=[], help="Sony frames to leave out (not meteors)")
    a = ap.parse_args()
    ox, oy, ow, oh = a.rect
    vg = json.load(open(a.vignette)); vig = vg["vignette"]; sets = vg["settings"]
    rows = {os.path.splitext(os.path.basename(r["file"]))[0]: r for r in csv.DictReader(open(a.exif))}
    g1 = np.array(json.load(open(a.gains))["gains_rgb"], np.float32)
    g2 = np.array(json.load(open(a.extra_gains))["extra_gains_rgb"], np.float32)
    exN = json.load(open(a.nikon_exif))
    nik = [(n, datetime.fromisoformat(exN[n][0]),
            np.array(json.load(open(os.path.join(a.nikon_pieces, n + ".json")))["centres"][0]))
           for n in json.load(open(a.nikon_info))["meteor_frames"]]
    sony = np.zeros((oh, ow, 3), np.float32); log = []; pairs = []; keep = []
    for spec in a.groups:
        work, pdir = spec.split(":")
        lens = json.load(open(os.path.join(work, "cross_R.json")))["lens"]
        CX, CY = 2 * lens["cx"] + 0.5, 2 * lens["cy"] + 0.5
        exS = json.load(open(os.path.join(work, "exif.json")))
        for fn in sorted(os.listdir(os.path.join(pdir, "pieces"))):
            if not fn.endswith(".json"):
                continue
            m = json.load(open(os.path.join(pdir, "pieces", fn)))
            if not m.get("ok"):
                continue
            if m["name"] in a.drop:
                log.append(dict(name=m["name"], used=False, why="dropped (--drop)")); continue
            n = m["name"]; t = datetime.fromisoformat(exS[n][0]) + timedelta(seconds=a.clock_offset)
            c = np.array(m["centres"][0])
            dup = [k for k, tk, ck in nik if abs((tk - t).total_seconds()) < a.dup_seconds + float(exS[n][2])
                   and np.linalg.norm(ck - c) < a.dup_px]
            bx0, by0, bx1, by1 = m["bbox"]
            ra, rb, ca, cb = max(by0, oy), min(by1, oy + oh), max(bx0, ox), min(bx1, ox + ow)
            if not dup and (ra >= rb or ca >= cb):
                log.append(dict(name=n, used=False, why="outside view")); continue
            st = json.loads(str(np.load(os.path.join(work, "cache", n + "_layer.npz"))["streaks"]))
            mid = np.mean([(np.array(s["p1"]) + np.array(s["p2"])) / 2 for s in st], 0) * 2 + 0.5
            rho = float(np.hypot(mid[0] - CX, mid[1] - CY) / np.hypot(CX, CY))
            setting = "ISO%s_%ss" % (rows[n]["iso"], rows[n]["exp"])
            if setting not in sets:
                log.append(dict(name=n, used=False, why="no scale for " + setting)); continue
            k = np.array(sets[setting]["scale_rgb"], np.float32) / V(vig, rho)
            p = clean_piece(np.load(os.path.join(pdir, "pieces", n + ".npy")) * k * g1) * g2
            if dup:
                pn = clean_piece(np.load(os.path.join(a.nikon_pieces, dup[0] + ".npy")) * g1) * g2
                pairs.append(dict(sony=n, nikon=dup[0], ratio_rgb=(pn.sum((0, 1)) / p.sum((0, 1))).tolist()))
                log.append(dict(name=n, used=False, why="same meteor as " + dup[0])); continue
            keep.append((n, p, (ra, rb, ca, cb, bx0, by0)))
            log.append(dict(name=n, used=True, time=exS[n][0], setting=setting, rho=round(rho, 3),
                            scale_rgb=np.round(k, 4).tolist()))
    corr = np.ones(3, np.float32)
    if pairs:
        R = np.array([q["ratio_rgb"] for q in pairs])
        print("paired meteors Nikon/Sony flux ratio R,G,B:"); [print("  ", q["sony"], q["nikon"], np.round(q["ratio_rgb"], 2)) for q in pairs]
        if a.pair_calibrate:
            corr = np.exp(np.median(np.log(R), 0)).astype(np.float32)
            print("  -> correction applied to all Sony meteors:", np.round(corr, 3))
    for n, p, (ra, rb, ca, cb, bx0, by0) in keep:
        p = recolor_measured(p * corr)
        sub = p[ra - by0:rb - by0, ca - bx0:cb - bx0]
        sony[ra - oy:rb - oy, ca - ox:cb - ox] += sub
    nl = tifffile.imread(a.nikon_layer).astype(np.float32)
    tifffile.imwrite(a.out, nl + sony, photometric="rgb")
    if a.sony_only:
        tifffile.imwrite(a.sony_only, sony, photometric="rgb")
    json.dump(dict(meteors=log, pairs=pairs, correction_rgb=corr.tolist(), clock_offset_s=a.clock_offset),
              open(a.out.replace(".tif", "_sony_log.json"), "w"), indent=1)
    used = [l for l in log if l["used"]]
    print(f"{len(used)} Sony meteors added; skipped: " + ", ".join(f"{l['name']} ({l['why']})" for l in log if not l["used"]))
    print("peak in layer: Nikon %.3f  Sony %.3f" % (nl.mean(2).max(), sony.mean(2).max()))


if __name__ == "__main__":
    main()
