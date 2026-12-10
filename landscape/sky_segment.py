import numpy as np, cv2, json
from scipy import ndimage as ndi
import os
P=os.environ.get("PFX","/Volumes/My Passport/meteor_work/output/大山合成_草稿/v2")
Gc=np.load(P+"_Gc.npy"); envc=np.load(P+"_envc.npy")
RAISE=int(os.environ.get("RAISE","250")); Gc=np.concatenate([Gc[RAISE:],np.repeat(Gc[-1:],RAISE,0)]); envc=envc-RAISE
H,W=Gc.shape[:2]; q=4
L=cv2.resize(Gc.mean(2),(W//q,H//q),interpolation=cv2.INTER_AREA)
lg=np.log(np.clip(L,1e-4,None)); lg=cv2.GaussianBlur(lg,(0,0),1.2)
gx=cv2.Sobel(lg,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(lg,cv2.CV_32F,0,1,ksize=3); gm=np.hypot(gx,gy)
env4=envc[::q][:W//q]/q; rows=np.arange(H//q)[:,None]
skyzone=rows<env4[None,:]-40
thr=np.percentile(gm[skyzone & (rows>H//q*0.3)],95)*1.0
# sky brightness model per column: linear fit in log over the sure-sky rows, extrapolated down
r0=np.clip(env4-110,0,None); r1=np.clip(env4-35,0,None)
mod=np.zeros_like(lg)
for c in range(lg.shape[1]):
    ys=np.arange(int(r0[c]),max(int(r1[c]),int(r0[c])+5))
    p=np.polyfit(ys,lg[ys,c],1); mod[:,c]=np.polyval(p,np.arange(lg.shape[0]))
mod=cv2.GaussianBlur(mod,(0,0),3)
cand=(gm<thr)&(np.abs(lg-mod)<0.07)&(rows<env4[None,:]+250)
seed=(rows>=r0[None,:])&(rows<r1[None,:])
cand=cand|seed
lab,n=ndi.label(cand); ids=set(np.unique(lab[seed]))-{0}
grown=np.isin(lab,list(ids))
grown=ndi.binary_opening(grown,iterations=2)
lab,n=ndi.label(grown); ids=set(np.unique(lab[seed]))-{0}; grown=np.isin(lab,list(ids))
sky=grown|(rows<r1[None,:])
sky=ndi.binary_fill_holes(~(~sky)) ; sky=~ndi.binary_fill_holes(~sky)   # no sky holes inside the mountain
np.save(P+"_skyseg.npy",sky)
v=np.clip(L/np.percentile(L,99.5),0,1)**0.6; o=np.dstack([v,v,v])
edge=sky^ndi.binary_erosion(sky); o[edge]=(0,1,0)
o=o[int(np.min(env4))-300:int(np.max(env4))+300]
cv2.imwrite("/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/seg.jpg",(np.clip(o,0,1)*255).astype(np.uint8)[...,::-1])
print(o.shape)
