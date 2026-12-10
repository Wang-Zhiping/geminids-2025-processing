# skyline of the Sony early big-mountain segment: sky = pixels where stars pass (temporal 5-sigma spikes over 40 frames),
# connected to the top edge; refined with the DP edge follower on the ground stack
import glob, sys, numpy as np, cv2, tifffile
sys.path.insert(0,"/Volumes/DATA/code/astro-sky-processing/pipeline")
from sky_background_preview import binned_lum
from landscape_stack import refine_ridge
M="/Volumes/My Passport/meteor_work/"; LL=M+"landscape_layers/sony_early_ground_1858-2027"
paths=[p for p in sorted(glob.glob("/Volumes/My Passport 1/Photo/202601/A7C2/10051213/WZP0*.ARW")) if "WZP08899"<=p.split("/")[-1][:8]<="WZP09191"]
land=tifffile.imread(LL+"_rgba_f32.tif").astype(np.float32); H,W=land.shape[:2]
sel=paths[::max(1,len(paths)//40)]
st=np.stack([cv2.resize(binned_lum(p)[:H//2,:W//2],(W//4,H//4),interpolation=cv2.INTER_AREA) for p in sel])   # quarter res
# a passing star is a one-frame spike; slow lighting changes (end of twilight) are not: compare with both neighbours
nb=np.maximum(st[:-2],st[2:]); d=st[1:-1]-nb
mad=np.median(np.abs(st[1:]-st[:-1]),0)*1.4826/np.sqrt(2)+1e-3
spk=(d>6*mad).sum(0).astype(np.float32)
dens=cv2.GaussianBlur(spk,(0,0),6)
thr=0.3*np.percentile(dens[:dens.shape[0]//4],50)          # top quarter is surely sky
sky=(dens>thr).astype(np.uint8)
n,lab=cv2.connectedComponents(sky); top=set(lab[0][lab[0]>0])
skyc=np.isin(lab,list(top))
h4,w4=skyc.shape; rows=np.arange(h4)[:,None]
# skyline per column: first ground row below the top-connected sky (no overhangs)
ridge4=np.array([np.argmin(skyc[:,c]) if (~skyc[:,c]).any() else h4 for c in range(w4)],np.float32)
from scipy.ndimage import median_filter
ridge4=median_filter(ridge4,size=9,mode="nearest")
ridge=cv2.resize(ridge4[None,:]*4.0,(W,1),interpolation=cv2.INTER_LINEAR)[0]
L=np.nan_to_num(land[...,:3]).mean(2)
r2=np.asarray(refine_ridge(L,ridge,band=60,jump=10))
ground=(np.arange(H)[:,None]>=r2[None,:]+2).astype(np.float32)
land[...,3]=cv2.GaussianBlur(ground,(0,0),1.2)
tifffile.imwrite(LL+"_motionsky_rgba_f32.tif",land,photometric="rgb",extrasamples=["unassalpha"])
cv2.imwrite("/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/early_dens.png",(np.clip(dens/np.percentile(dens,99),0,1)*255).astype(np.uint8))
print("ground fraction",round(float(ground.mean()),3),"ridge rows",int(r2.min()),int(r2.max()))
