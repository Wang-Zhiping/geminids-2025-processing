# skyline of the Sony early big-mountain segment from star motion (moving stars = sky), refined on the ground stack
import glob, sys, numpy as np, cv2, tifffile
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline")
from sky_background_preview import sky_mask_from_motion, binned_lum
from landscape_stack import refine_ridge
M="/Volumes/My Passport/meteor_work/"; LL=M+"landscape_layers/sony_early_ground_1858-2027"
paths=[p for p in sorted(glob.glob("/Volumes/My Passport 1/Photo/202601/A7C2/10051213/WZP0*.ARW")) if "WZP08899"<=p.split("/")[-1][:8]<="WZP09191"]
land=tifffile.imread(LL+"_rgba_f32.tif").astype(np.float32); H,W=land.shape[:2]
sh=binned_lum(paths[0]).shape; print("frames",len(paths),"binned",sh,"land",land.shape)
sky,dens=sky_mask_from_motion(paths,sh,n=40)
np.save(LL+"_motion_dens.npy",dens)
sky=sky[:H//2,:W//2]; sh=sky.shape          # land = raw_visible[:H,:W] (zero sensor border dropped)
ridge_h=np.array([np.argmin(sky[:,c]) if (~sky[:,c]).any() else sh[0] for c in range(sh[1])],np.float32)
ridge=cv2.resize(ridge_h[None,:]*2.0,(W,1),interpolation=cv2.INTER_LINEAR)[0]
L=np.nan_to_num(land[...,:3]).mean(2)
r2=refine_ridge(L,ridge,band=90,jump=10)
rows=np.arange(H)[:,None]; ground=(rows>=np.asarray(r2)[None,:]+2).astype(np.float32)
al=cv2.GaussianBlur(ground,(0,0),1.2)
land[...,3]=al; tifffile.imwrite(LL+"_motionsky_rgba_f32.tif",land,photometric="rgb",extrasamples=["unassalpha"])
np.save(LL+"_motionsky_ridge.npy",np.asarray(r2)); print("ground fraction",round(float(al.mean()),3),"ridge rows",int(np.min(r2)),int(np.max(r2)))
