import sys; sys.path.insert(0,".")
import numpy as np, cv2, tifffile
from star_ca_fix import rl_refocus, star_colour_fix, recalibrate
from export_look import look_params, apply_look
T="/data/meteor_work/scratch/"
full=tifffile.imread("/data/meteor_work/sky_layers/view2_0242-0404_extended_sky_starcal_bgfree_d4_linear_f32.tif")
regs={"pleiades_side":(1832+400,5480+300),"m42":(4115,3040),"rosette":(2250,2280),"bright":(2900,4000)}
# crop a big tile around each region to run quickly (border effects ok in centre)
rows=[]
lo,span=look_params(full)
for nm,(y,x) in regs.items():
    t=full[y-700:y+700,x-900:x+900].copy()
    r=rl_refocus(t)
    outs=[t]
    for b in (40,400,4000):
        f=star_colour_fix(r,bright=b); outs.append(f)
    c=lambda z:z[700-200:700+200,900-300:900+300]
    rows.append(np.hstack([(np.clip(apply_look(np.nan_to_num(c(o)),lo,span),0,1)*255).astype(np.uint8)[...,::-1] for o in outs]))
cv2.imwrite(T+"t6.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,88])
