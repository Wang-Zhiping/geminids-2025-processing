import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.getcwd())
import meteor_composite as mc
from meteor_layer import pix_map, remap3
from sky_stack import develop, _cached
from landscape_stack import raw_info
M="/data/meteor_work"; S="/data/raw/A7C2"
cvj=json.load(open(M+"/sky_tmp_nikon_0242_0404/canvas.json")); LD=cvj["lens"]
cj=json.load(open(M+"/claude_sony/composite_16mm/cross_R.json")); LS=cj["lens"]
gd=np.load(cj["dst_geometry"]); Rref=dict(zip([str(x) for x in gd["names"]], gd["R"]))["NKO_6883"]
dp="/data/raw/D600/DCIM/610ND600/NKO_6883.NEF"
imgD,_=develop(dp,raw_info(dp),_cached(M+"/calibration/hotmap_nikon.npy"),_cached(M+"/calibration/flat_nikon.npy"))
H,W=imgD.shape[:2]; F,CX,CY=2*LD["focal_px"],2*LD["cx"]+.5,2*LD["cy"]+.5
sp=S+"/10251214/WZP00143.ARW"; imgS,_=develop(sp,raw_info(sp),None,None)
src=dict(F=2*LS["focal_px"],CX=2*LS["cx"]+.5,CY=2*LS["cy"]+.5,k1=LS["k1"],k2=LS["k2"])
mc.set_lens(LD["k1"],LD["k2"]); mx,my=pix_map(np.array(cj["R"]["WZP00143"]),Rref,0,0,W,H,F,CX,CY,src=src)
onD=remap3(imgS,mx,my,cv2.INTER_LINEAR)
st=np.load(M+"/claude_nikon_composite/cache/NKO_6883_stars.npy"); xy=2*st[:,:2]+.5
offs=[]
for x,y in xy[:200]:
    xi,yi=int(round(x)),int(round(y))
    if xi<30 or yi<30 or xi>W-31 or yi>H-31: continue
    w=cv2.GaussianBlur(onD[yi-30:yi+31,xi-30:xi+31,1],(0,0),2); j=np.unravel_index(np.argmax(w),w.shape)
    wd=cv2.GaussianBlur(imgD[yi-30:yi+31,xi-30:xi+31,1],(0,0),2); k=np.unravel_index(np.argmax(wd),wd.shape)
    offs.append((j[1]-k[1], j[0]-k[0]))
o=np.array(offs); print("offset Sony-Nikon (px) median", np.median(o,0), "abs pctl", np.percentile(np.hypot(*o.T),[25,50,75,90]))
np.save("/data/meteor_work/scratch/onD_crop.npy", onD[1500:2500,2500:3500]); np.save("/data/meteor_work/scratch/D_crop.npy", imgD[1500:2500,2500:3500])
def st8(a):
    lo=np.percentile(a,5,axis=(0,1)); hi=np.percentile(a,99.7,axis=(0,1)); return (np.clip((a-lo)/(hi-lo),0,1)**0.5*255).astype(np.uint8)[...,::-1]
cv2.imwrite("/data/meteor_work/scratch/chk.jpg", np.hstack([st8(imgD[1500:2100,2500:3100]), st8(onD[1500:2100,2500:3100])]))
